// Built by scripts/build-web.sh from demo/web/src; do not edit.
var __defProp = Object.defineProperty;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __esm = (fn, res, err) => function __init() {
  if (err) throw err[0];
  try {
    return fn && (res = (0, fn[__getOwnPropNames(fn)[0]])(fn = 0)), res;
  } catch (e) {
    throw err = [e], e;
  }
};
var __export = (target, all) => {
  for (var name in all)
    __defProp(target, name, { get: all[name], enumerable: true });
};

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/names.js
function protoCamelCase(snakeCase) {
  let capNext = false;
  const b = [];
  for (let i = 0; i < snakeCase.length; i++) {
    let c = snakeCase.charAt(i);
    switch (c) {
      case "_":
        capNext = true;
        break;
      case "0":
      case "1":
      case "2":
      case "3":
      case "4":
      case "5":
      case "6":
      case "7":
      case "8":
      case "9":
        b.push(c);
        capNext = false;
        break;
      default:
        if (capNext) {
          capNext = false;
          c = c.toUpperCase();
        }
        b.push(c);
        break;
    }
  }
  return b.join("");
}
function protoSnakeCase(lowerCamelCase) {
  return lowerCamelCase.replace(/[A-Z]/g, (letter) => "_" + letter.toLowerCase());
}
function safeObjectProperty(name) {
  return reservedObjectProperties.has(name) ? name + "$" : name;
}
var reservedObjectProperties;
var init_names = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/names.js"() {
    reservedObjectProperties = /* @__PURE__ */ new Set([
      // names reserved by JavaScript
      "constructor",
      "toString",
      "toJSON",
      "valueOf"
    ]);
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/varint.js
function varint64read() {
  const buf = this.buf;
  let pos = this.pos;
  let lo = 0;
  let hi = 0;
  for (let shift = 0; shift < 28; shift += 7) {
    const b = buf[pos++];
    lo |= (b & 127) << shift;
    if ((b & 128) == 0) {
      this.pos = pos;
      this.assertBounds();
      this.varint64Lo = lo;
      this.varint64Hi = hi;
      return;
    }
  }
  const middleByte = buf[pos++];
  lo |= (middleByte & 15) << 28;
  hi = (middleByte & 112) >> 4;
  if ((middleByte & 128) == 0) {
    this.pos = pos;
    this.assertBounds();
    this.varint64Lo = lo;
    this.varint64Hi = hi;
    return;
  }
  for (let shift = 3; shift <= 31; shift += 7) {
    const b = buf[pos++];
    hi |= (b & 127) << shift;
    if ((b & 128) == 0) {
      this.pos = pos;
      this.assertBounds();
      this.varint64Lo = lo;
      this.varint64Hi = hi;
      return;
    }
  }
  throw new Error("invalid varint");
}
function int64FromString(dec6) {
  const minus = dec6[0] === "-";
  if (minus) {
    dec6 = dec6.slice(1);
  }
  const base2 = 1e6;
  let lowBits = 0;
  let highBits = 0;
  function add1e6digit(begin, end) {
    const digit1e6 = Number(dec6.slice(begin, end));
    highBits *= base2;
    lowBits = lowBits * base2 + digit1e6;
    if (lowBits >= TWO_PWR_32_DBL) {
      highBits = highBits + (lowBits / TWO_PWR_32_DBL | 0);
      lowBits = lowBits % TWO_PWR_32_DBL;
    }
  }
  add1e6digit(-24, -18);
  add1e6digit(-18, -12);
  add1e6digit(-12, -6);
  add1e6digit(-6);
  return minus ? negate(lowBits, highBits) : newBits(lowBits, highBits);
}
function int64ToString(lo, hi) {
  let bits = newBits(lo, hi);
  const negative = bits.hi & 2147483648;
  if (negative) {
    bits = negate(bits.lo, bits.hi);
  }
  const result2 = uInt64ToString(bits.lo, bits.hi);
  return negative ? "-" + result2 : result2;
}
function uInt64ToString(lo, hi) {
  ({ lo, hi } = toUnsigned(lo, hi));
  if (hi <= 2097151) {
    return String(TWO_PWR_32_DBL * hi + lo);
  }
  const low = lo & 16777215;
  const mid = (lo >>> 24 | hi << 8) & 16777215;
  const high = hi >> 16 & 65535;
  let digitA = low + mid * 6777216 + high * 6710656;
  let digitB = mid + high * 8147497;
  let digitC = high * 2;
  const base2 = 1e7;
  if (digitA >= base2) {
    digitB += Math.floor(digitA / base2);
    digitA %= base2;
  }
  if (digitB >= base2) {
    digitC += Math.floor(digitB / base2);
    digitB %= base2;
  }
  return digitC.toString() + decimalFrom1e7WithLeadingZeros(digitB) + decimalFrom1e7WithLeadingZeros(digitA);
}
function toUnsigned(lo, hi) {
  return { lo: lo >>> 0, hi: hi >>> 0 };
}
function newBits(lo, hi) {
  return { lo: lo | 0, hi: hi | 0 };
}
function negate(lowBits, highBits) {
  highBits = ~highBits;
  if (lowBits) {
    lowBits = ~lowBits + 1;
  } else {
    highBits += 1;
  }
  return newBits(lowBits, highBits);
}
function varint32write(value, bytes4) {
  if (value >>> 0 < 128) {
    bytes4.push(value);
    return;
  }
  if (value >= 0) {
    while (value > 127) {
      bytes4.push(value & 127 | 128);
      value = value >>> 7;
    }
    bytes4.push(value);
  } else {
    for (let i = 0; i < 9; i++) {
      bytes4.push(value & 127 | 128);
      value = value >> 7;
    }
    bytes4.push(1);
  }
}
function varint32read() {
  let b = this.buf[this.pos++];
  if ((b & 128) === 0) {
    this.assertBounds();
    return b;
  }
  let result2 = b & 127;
  b = this.buf[this.pos++];
  result2 |= (b & 127) << 7;
  if ((b & 128) === 0) {
    this.assertBounds();
    return result2;
  }
  b = this.buf[this.pos++];
  result2 |= (b & 127) << 14;
  if ((b & 128) === 0) {
    this.assertBounds();
    return result2;
  }
  b = this.buf[this.pos++];
  result2 |= (b & 127) << 21;
  if ((b & 128) === 0) {
    this.assertBounds();
    return result2;
  }
  b = this.buf[this.pos++];
  result2 |= (b & 15) << 28;
  for (let readBytes = 5; (b & 128) !== 0 && readBytes < 10; readBytes++)
    b = this.buf[this.pos++];
  if ((b & 128) !== 0)
    throw new Error("invalid varint");
  this.assertBounds();
  return result2 >>> 0;
}
var TWO_PWR_32_DBL, decimalFrom1e7WithLeadingZeros;
var init_varint = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/varint.js"() {
    TWO_PWR_32_DBL = 4294967296;
    decimalFrom1e7WithLeadingZeros = (digit1e7) => {
      const partial = String(digit1e7);
      return "0000000".slice(partial.length) + partial;
    };
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/proto-int64.js
function makeInt64Support() {
  const dv = new DataView(new ArrayBuffer(8));
  const ok = typeof BigInt === "function" && typeof dv.getBigInt64 === "function" && typeof dv.getBigUint64 === "function" && typeof dv.setBigInt64 === "function" && typeof dv.setBigUint64 === "function" && (!!globalThis.Deno || !!globalThis.Bun || typeof process != "object" || typeof process.env != "object" || process.env.BUF_BIGINT_DISABLE !== "1");
  if (ok) {
    const MIN = BigInt("-9223372036854775808");
    const MAX = BigInt("9223372036854775807");
    const UMIN = BigInt("0");
    const UMAX = BigInt("18446744073709551615");
    return {
      zero: BigInt(0),
      supported: true,
      parse(value) {
        const bi = typeof value == "bigint" ? value : BigInt(value);
        if (bi > MAX || bi < MIN) {
          throw new Error(`invalid int64: ${value}`);
        }
        return bi;
      },
      uParse(value) {
        const bi = typeof value == "bigint" ? value : BigInt(value);
        if (bi > UMAX || bi < UMIN) {
          throw new Error(`invalid uint64: ${value}`);
        }
        return bi;
      },
      enc(value) {
        dv.setBigInt64(0, this.parse(value), true);
        return {
          lo: dv.getInt32(0, true),
          hi: dv.getInt32(4, true)
        };
      },
      uEnc(value) {
        dv.setBigInt64(0, this.uParse(value), true);
        return {
          lo: dv.getInt32(0, true),
          hi: dv.getInt32(4, true)
        };
      },
      dec(lo, hi) {
        dv.setInt32(0, lo, true);
        dv.setInt32(4, hi, true);
        return dv.getBigInt64(0, true);
      },
      uDec(lo, hi) {
        dv.setInt32(0, lo, true);
        dv.setInt32(4, hi, true);
        return dv.getBigUint64(0, true);
      }
    };
  }
  return {
    zero: "0",
    supported: false,
    parse(value) {
      if (typeof value != "string") {
        value = value.toString();
      }
      assertInt64String(value);
      return value;
    },
    uParse(value) {
      if (typeof value != "string") {
        value = value.toString();
      }
      assertUInt64String(value);
      return value;
    },
    enc(value) {
      if (typeof value != "string") {
        value = value.toString();
      }
      assertInt64String(value);
      return int64FromString(value);
    },
    uEnc(value) {
      if (typeof value != "string") {
        value = value.toString();
      }
      assertUInt64String(value);
      return int64FromString(value);
    },
    dec(lo, hi) {
      return int64ToString(lo, hi);
    },
    uDec(lo, hi) {
      return uInt64ToString(lo, hi);
    }
  };
}
function assertInt64String(value) {
  if (!/^-?[0-9]+$/.test(value)) {
    throw new Error("invalid int64: " + value);
  }
}
function assertUInt64String(value) {
  if (!/^[0-9]+$/.test(value)) {
    throw new Error("invalid uint64: " + value);
  }
}
var protoInt64;
var init_proto_int64 = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/proto-int64.js"() {
    init_varint();
    protoInt64 = /* @__PURE__ */ makeInt64Support();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/descriptors.js
var ScalarType;
var init_descriptors = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/descriptors.js"() {
    (function(ScalarType2) {
      ScalarType2[ScalarType2["DOUBLE"] = 1] = "DOUBLE";
      ScalarType2[ScalarType2["FLOAT"] = 2] = "FLOAT";
      ScalarType2[ScalarType2["INT64"] = 3] = "INT64";
      ScalarType2[ScalarType2["UINT64"] = 4] = "UINT64";
      ScalarType2[ScalarType2["INT32"] = 5] = "INT32";
      ScalarType2[ScalarType2["FIXED64"] = 6] = "FIXED64";
      ScalarType2[ScalarType2["FIXED32"] = 7] = "FIXED32";
      ScalarType2[ScalarType2["BOOL"] = 8] = "BOOL";
      ScalarType2[ScalarType2["STRING"] = 9] = "STRING";
      ScalarType2[ScalarType2["BYTES"] = 12] = "BYTES";
      ScalarType2[ScalarType2["UINT32"] = 13] = "UINT32";
      ScalarType2[ScalarType2["SFIXED32"] = 15] = "SFIXED32";
      ScalarType2[ScalarType2["SFIXED64"] = 16] = "SFIXED64";
      ScalarType2[ScalarType2["SINT32"] = 17] = "SINT32";
      ScalarType2[ScalarType2["SINT64"] = 18] = "SINT64";
    })(ScalarType || (ScalarType = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/scalar.js
function scalarZeroValue(type, longAsString) {
  switch (type) {
    case ScalarType.STRING:
      return "";
    case ScalarType.BOOL:
      return false;
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      return 0;
    case ScalarType.INT64:
    case ScalarType.UINT64:
    case ScalarType.SFIXED64:
    case ScalarType.FIXED64:
    case ScalarType.SINT64:
      return longAsString ? "0" : protoInt64.zero;
    case ScalarType.BYTES:
      return new Uint8Array(0);
    default:
      return 0;
  }
}
function isScalarZeroValue(type, value) {
  switch (type) {
    case ScalarType.BOOL:
      return value === false;
    case ScalarType.STRING:
      return value === "";
    case ScalarType.BYTES:
      return value instanceof Uint8Array && !value.byteLength;
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      return Object.is(value, 0);
    default:
      return value == 0;
  }
}
var init_scalar = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/scalar.js"() {
    init_proto_int64();
    init_descriptors();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/unsafe.js
function unsafeOneofCase(target, oneof) {
  const c = target[oneof.localName].case;
  if (c === void 0) {
    return c;
  }
  return oneof.fields.find((f) => f.localName === c);
}
function unsafeIsSet(target, field3) {
  const name = field3.localName;
  if (field3.oneof) {
    return target[field3.oneof.localName].case === name;
  }
  if (field3.presence != IMPLICIT) {
    return target[name] !== void 0 && Object.prototype.hasOwnProperty.call(target, name);
  }
  switch (field3.fieldKind) {
    case "list":
      return target[name].length > 0;
    case "map":
      return Object.keys(target[name]).length > 0;
    case "scalar":
      return !isScalarZeroValue(field3.scalar, target[name]);
    case "enum":
      return target[name] !== field3.enum.values[0].number;
  }
  throw new Error("message field with implicit presence");
}
function unsafeIsSetExplicit(target, localName) {
  return Object.prototype.hasOwnProperty.call(target, localName) && target[localName] !== void 0;
}
function unsafeGet(target, field3) {
  if (field3.oneof) {
    const oneof = target[field3.oneof.localName];
    if (oneof.case === field3.localName) {
      return oneof.value;
    }
    return void 0;
  }
  return target[field3.localName];
}
function unsafeSet(target, field3, value) {
  if (field3.oneof) {
    target[field3.oneof.localName] = {
      case: field3.localName,
      value
    };
  } else {
    target[field3.localName] = value;
  }
}
function setOwn(obj, key4, value) {
  if (key4 === "__proto__") {
    Object.defineProperty(obj, "__proto__", {
      value,
      writable: true,
      enumerable: true,
      configurable: true
    });
  } else {
    obj[key4] = value;
  }
}
function getOwn(obj, key4) {
  return Object.prototype.hasOwnProperty.call(obj, key4) ? obj[key4] : void 0;
}
function unsafeClear(target, field3) {
  const name = field3.localName;
  if (field3.oneof) {
    const oneofLocalName = field3.oneof.localName;
    if (target[oneofLocalName].case === name) {
      target[oneofLocalName] = { case: void 0 };
    }
  } else if (field3.presence != IMPLICIT) {
    delete target[name];
  } else {
    switch (field3.fieldKind) {
      case "map":
        target[name] = {};
        break;
      case "list":
        target[name] = [];
        break;
      case "enum":
        target[name] = field3.enum.values[0].number;
        break;
      case "scalar":
        target[name] = scalarZeroValue(field3.scalar, field3.longAsString);
        break;
    }
  }
}
var IMPLICIT, unsafeLocal;
var init_unsafe = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/unsafe.js"() {
    init_scalar();
    IMPLICIT = 2;
    unsafeLocal = /* @__PURE__ */ Symbol.for("reflect unsafe local");
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/restore-json-names.js
function restoreJsonNames(message) {
  for (const f of message.field) {
    if (!unsafeIsSetExplicit(f, "jsonName")) {
      f.jsonName = protoCamelCase(f.name);
    }
  }
  message.nestedType.forEach(restoreJsonNames);
}
var init_restore_json_names = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/restore-json-names.js"() {
    init_names();
    init_unsafe();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/text-format.js
function parseTextFormatEnumValue(descEnum, value) {
  const enumValue = descEnum.values.find((v) => v.name === value);
  if (!enumValue) {
    throw new Error(`cannot parse ${descEnum} default value: ${value}`);
  }
  return enumValue.number;
}
function parseTextFormatScalarValue(type, value) {
  switch (type) {
    case ScalarType.STRING:
      return value;
    case ScalarType.BYTES: {
      const u = unescapeBytesDefaultValue(value);
      if (u === false) {
        throw new Error(`cannot parse ${ScalarType[type]} default value: ${value}`);
      }
      return u;
    }
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      return protoInt64.parse(value);
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
      return protoInt64.uParse(value);
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      switch (value) {
        case "inf":
          return Number.POSITIVE_INFINITY;
        case "-inf":
          return Number.NEGATIVE_INFINITY;
        case "nan":
          return Number.NaN;
        default:
          return parseFloat(value);
      }
    case ScalarType.BOOL:
      return value === "true";
    case ScalarType.INT32:
    case ScalarType.UINT32:
    case ScalarType.SINT32:
    case ScalarType.FIXED32:
    case ScalarType.SFIXED32:
      return parseInt(value, 10);
  }
}
function unescapeBytesDefaultValue(str2) {
  const b = [];
  const input2 = {
    tail: str2,
    c: "",
    next() {
      if (this.tail.length == 0) {
        return false;
      }
      this.c = this.tail[0];
      this.tail = this.tail.substring(1);
      return true;
    },
    take(n2) {
      if (this.tail.length >= n2) {
        const r = this.tail.substring(0, n2);
        this.tail = this.tail.substring(n2);
        return r;
      }
      return false;
    }
  };
  while (input2.next()) {
    switch (input2.c) {
      case "\\":
        if (input2.next()) {
          switch (input2.c) {
            case "\\":
              b.push(input2.c.charCodeAt(0));
              break;
            case "b":
              b.push(8);
              break;
            case "f":
              b.push(12);
              break;
            case "n":
              b.push(10);
              break;
            case "r":
              b.push(13);
              break;
            case "t":
              b.push(9);
              break;
            case "v":
              b.push(11);
              break;
            case "0":
            case "1":
            case "2":
            case "3":
            case "4":
            case "5":
            case "6":
            case "7": {
              const s2 = input2.c;
              const t = input2.take(2);
              if (t === false) {
                return false;
              }
              const n2 = parseInt(s2 + t, 8);
              if (Number.isNaN(n2)) {
                return false;
              }
              b.push(n2);
              break;
            }
            case "x": {
              const s2 = input2.c;
              const t = input2.take(2);
              if (t === false) {
                return false;
              }
              const n2 = parseInt(s2 + t, 16);
              if (Number.isNaN(n2)) {
                return false;
              }
              b.push(n2);
              break;
            }
            case "u": {
              const s2 = input2.c;
              const t = input2.take(4);
              if (t === false) {
                return false;
              }
              const n2 = parseInt(s2 + t, 16);
              if (Number.isNaN(n2)) {
                return false;
              }
              const chunk = new Uint8Array(4);
              const view = new DataView(chunk.buffer);
              view.setInt32(0, n2, true);
              b.push(chunk[0], chunk[1], chunk[2], chunk[3]);
              break;
            }
            case "U": {
              const s2 = input2.c;
              const t = input2.take(8);
              if (t === false) {
                return false;
              }
              const tc = protoInt64.uEnc(s2 + t);
              const chunk = new Uint8Array(8);
              const view = new DataView(chunk.buffer);
              view.setInt32(0, tc.lo, true);
              view.setInt32(4, tc.hi, true);
              b.push(chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]);
              break;
            }
          }
        }
        break;
      default:
        b.push(input2.c.charCodeAt(0));
    }
  }
  return new Uint8Array(b);
}
var init_text_format = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/text-format.js"() {
    init_descriptors();
    init_proto_int64();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/nested-types.js
function* nestedTypes(desc) {
  switch (desc.kind) {
    case "file":
      for (const message of desc.messages) {
        yield message;
        yield* nestedTypes(message);
      }
      yield* desc.enums;
      yield* desc.services;
      yield* desc.extensions;
      break;
    case "message":
      for (const message of desc.nestedMessages) {
        yield message;
        yield* nestedTypes(message);
      }
      yield* desc.nestedEnums;
      yield* desc.nestedExtensions;
      break;
  }
}
var init_nested_types = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/nested-types.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/text-encoding.js
function configureTextEncoding(textEncoding) {
  var _a;
  te = Object.assign(Object.assign({}, textEncoding), { encodeUtf8Into: (_a = textEncoding.encodeUtf8Into) !== null && _a !== void 0 ? _a : emulateEncodeInto(textEncoding.encodeUtf8.bind(textEncoding)) });
}
function getTextEncoding() {
  if (!te) {
    const globals = globalThis;
    if (!globals.TextEncoder || !globals.TextDecoder) {
      throw new Error("encoding API missing: install TextEncoder and TextDecoder on globalThis");
    }
    const textEncoder = new globals.TextEncoder();
    const textDecoder = new globals.TextDecoder();
    let textDecoderStrict;
    const config = {
      encodeUtf8(text) {
        return textEncoder.encode(text);
      },
      decodeUtf8(bytes4, strict) {
        if (strict) {
          if (!textDecoderStrict) {
            textDecoderStrict = new globals.TextDecoder("utf-8", {
              fatal: true
            });
          }
          return textDecoderStrict.decode(bytes4);
        }
        return textDecoder.decode(bytes4);
      },
      checkUtf8(text) {
        try {
          encodeURIComponent(text);
          return true;
        } catch (_) {
          return false;
        }
      }
    };
    if (textEncoder.encodeInto) {
      config.encodeUtf8Into = textEncoder.encodeInto.bind(textEncoder);
    }
    const nativeStringIsWellFormed = String.prototype.isWellFormed;
    if (nativeStringIsWellFormed) {
      config.checkUtf8 = (text) => {
        return nativeStringIsWellFormed.call(text);
      };
    }
    configureTextEncoding(config);
  }
  return te;
}
function emulateEncodeInto(encodeUtf8) {
  return (text, dest) => {
    const bytes4 = encodeUtf8(text);
    dest.set(bytes4);
    return { written: bytes4.byteLength };
  };
}
var te;
var init_text_encoding = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/text-encoding.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/binary-encoding.js
function varint32Size(value) {
  if (value < 128)
    return 1;
  if (value < 16384)
    return 2;
  if (value < 2097152)
    return 3;
  if (value < 268435456)
    return 4;
  return 5;
}
function assertInt32(arg) {
  if (typeof arg == "string") {
    arg = Number(arg);
  } else if (typeof arg != "number") {
    throw new Error("invalid int32: " + typeof arg);
  }
  if (!Number.isInteger(arg) || arg > INT32_MAX || arg < INT32_MIN)
    throw new Error("invalid int32: " + arg);
}
function assertUInt32(arg) {
  if (typeof arg == "string") {
    arg = Number(arg);
  } else if (typeof arg != "number") {
    throw new Error("invalid uint32: " + typeof arg);
  }
  if (!Number.isInteger(arg) || arg > UINT32_MAX || arg < 0)
    throw new Error("invalid uint32: " + arg);
}
function assertFloat32(arg) {
  if (typeof arg == "string") {
    const o = arg;
    arg = Number(arg);
    if (Number.isNaN(arg) && o !== "NaN") {
      throw new Error("invalid float32: " + o);
    }
  } else if (typeof arg != "number") {
    throw new Error("invalid float32: " + typeof arg);
  }
  if (!Number.isFinite(Math.fround(arg)) && Number.isFinite(arg)) {
    throw new Error("invalid float32: " + arg);
  }
}
var WireType, UINT32_MAX, INT32_MAX, INT32_MIN, BinaryWriter, INITIAL_SIZE, DEFAULT_LEN_PREFIX_SIZE, EMPTY_BUFFER, EMPTY_VIEW, ASCII_MAX_LENGTH, BinaryReader;
var init_binary_encoding = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/binary-encoding.js"() {
    init_varint();
    init_proto_int64();
    init_text_encoding();
    (function(WireType2) {
      WireType2[WireType2["Varint"] = 0] = "Varint";
      WireType2[WireType2["Bit64"] = 1] = "Bit64";
      WireType2[WireType2["LengthDelimited"] = 2] = "LengthDelimited";
      WireType2[WireType2["StartGroup"] = 3] = "StartGroup";
      WireType2[WireType2["EndGroup"] = 4] = "EndGroup";
      WireType2[WireType2["Bit32"] = 5] = "Bit32";
    })(WireType || (WireType = {}));
    UINT32_MAX = 4294967295;
    INT32_MAX = 2147483647;
    INT32_MIN = -2147483648;
    BinaryWriter = class {
      constructor(encodeUtf8) {
        this.stackPos = [];
        this.encodeUtf8Into = encodeUtf8 ? emulateEncodeInto(encodeUtf8) : getTextEncoding().encodeUtf8Into;
        this.buffer = EMPTY_BUFFER;
        this.viewCache = EMPTY_VIEW;
        this.pos = 0;
      }
      ensureCapacity(size2) {
        const required = this.pos + size2;
        if (required > this.buffer.length) {
          let newLen = this.buffer.length || INITIAL_SIZE;
          while (newLen < required)
            newLen *= 2;
          const newBuf = new Uint8Array(newLen);
          if (this.pos > 0)
            newBuf.set(this.buffer);
          this.buffer = newBuf;
        }
      }
      /**
       * The DataView over `buffer`, rebuilt only if the buffer has grown since it
       * was last used.
       */
      view() {
        const bytes4 = this.buffer;
        const view = this.viewCache;
        if (view.byteLength === bytes4.byteLength)
          return view;
        const newView = new DataView(bytes4.buffer);
        this.viewCache = newView;
        return newView;
      }
      /**
       * Return all bytes written and reset this writer.
       */
      finish() {
        const result2 = this.buffer.slice(0, this.pos);
        this.pos = 0;
        this.stackPos = [];
        return result2;
      }
      /**
       * Start a new fork for length-delimited data like a message
       * or a packed repeated field.
       *
       * Must be joined later with `join()`.
       */
      fork() {
        this.stackPos.push(this.pos);
        this.ensureCapacity(DEFAULT_LEN_PREFIX_SIZE);
        this.buffer[this.pos++] = 0;
        return this;
      }
      /**
       * Join the last fork. Write its length and bytes, then
       * return to the previous state.
       */
      join() {
        const forkPos = this.stackPos.pop();
        if (forkPos === void 0)
          throw new Error("invalid state, fork stack empty");
        const len = this.pos - forkPos - DEFAULT_LEN_PREFIX_SIZE;
        const lenPrefixSize = varint32Size(len);
        if (lenPrefixSize > DEFAULT_LEN_PREFIX_SIZE) {
          this.ensureCapacity(lenPrefixSize - DEFAULT_LEN_PREFIX_SIZE);
          this.buffer.copyWithin(forkPos + lenPrefixSize, forkPos + DEFAULT_LEN_PREFIX_SIZE, this.pos);
        }
        this.pos = forkPos;
        this.uint32(len);
        this.pos += len;
        return this;
      }
      /**
       * Writes a tag (field number and wire type).
       *
       * Equivalent to `uint32( (fieldNo << 3 | type) >>> 0 )`.
       *
       * Generated code should compute the tag ahead of time and call `uint32()`.
       */
      tag(fieldNo, type) {
        return this.uint32((fieldNo << 3 | type) >>> 0);
      }
      /**
       * Write a chunk of raw bytes.
       */
      raw(chunk) {
        this.ensureCapacity(chunk.length);
        this.buffer.set(chunk, this.pos);
        this.pos += chunk.length;
        return this;
      }
      /**
       * Write a `uint32` value, an unsigned 32 bit varint.
       */
      uint32(value) {
        assertUInt32(value);
        this.ensureCapacity(5);
        if (value < 128) {
          this.buffer[this.pos++] = value;
          return this;
        }
        while (value > 127) {
          this.buffer[this.pos++] = value & 127 | 128;
          value >>>= 7;
        }
        this.buffer[this.pos++] = value;
        return this;
      }
      /**
       * Write a `int32` value, a signed 32 bit varint.
       */
      int32(value) {
        assertInt32(value);
        if (value >= 0) {
          return this.uint32(value);
        }
        this.ensureCapacity(10);
        for (let i = 0; i < 9; i++) {
          this.buffer[this.pos++] = value & 127 | 128;
          value >>= 7;
        }
        this.buffer[this.pos++] = 1;
        return this;
      }
      /**
       * Write a `bool` value, a varint.
       */
      bool(value) {
        this.ensureCapacity(1);
        this.buffer[this.pos++] = value ? 1 : 0;
        return this;
      }
      /**
       * Write a `bytes` value, length-delimited arbitrary data.
       */
      bytes(value) {
        this.uint32(value.byteLength);
        return this.raw(value);
      }
      /**
       * Write a `string` value, length-delimited data converted to UTF-8 text.
       */
      string(value) {
        if (typeof value !== "string") {
          value = String(value);
        }
        const len = value.length;
        if (len <= ASCII_MAX_LENGTH) {
          this.ensureCapacity(len + 1);
          const ascii = this.buffer;
          let pos = this.pos;
          ascii[pos++] = len;
          let i = 0;
          for (; i < len; i++) {
            const code = value.charCodeAt(i);
            if (code > 127)
              break;
            ascii[pos++] = code;
          }
          if (i == len) {
            this.pos = pos;
            return this;
          }
        }
        this.ensureCapacity(len * 3 + 5);
        const lenPrefixSizeGuess = varint32Size(len);
        const buf = this.buffer;
        const start3 = this.pos;
        const { written: written3 } = this.encodeUtf8Into(value, buf.subarray(start3 + lenPrefixSizeGuess));
        const lenPrefixSize = varint32Size(written3);
        if (lenPrefixSize != lenPrefixSizeGuess) {
          buf.copyWithin(start3 + lenPrefixSize, start3 + lenPrefixSizeGuess, start3 + lenPrefixSizeGuess + written3);
        }
        this.uint32(written3);
        this.pos += written3;
        return this;
      }
      /**
       * Write a `float` value, 32-bit floating point number.
       */
      float(value) {
        assertFloat32(value);
        this.ensureCapacity(4);
        this.view().setFloat32(this.pos, value, true);
        this.pos += 4;
        return this;
      }
      /**
       * Write a `double` value, a 64-bit floating point number.
       */
      double(value) {
        this.ensureCapacity(8);
        this.view().setFloat64(this.pos, value, true);
        this.pos += 8;
        return this;
      }
      /**
       * Write a `fixed32` value, an unsigned, fixed-length 32-bit integer.
       */
      fixed32(value) {
        assertUInt32(value);
        this.ensureCapacity(4);
        this.view().setUint32(this.pos, value, true);
        this.pos += 4;
        return this;
      }
      /**
       * Write a `sfixed32` value, a signed, fixed-length 32-bit integer.
       */
      sfixed32(value) {
        assertInt32(value);
        this.ensureCapacity(4);
        this.view().setInt32(this.pos, value, true);
        this.pos += 4;
        return this;
      }
      /**
       * Write a `sint32` value, a signed, zigzag-encoded 32-bit varint.
       */
      sint32(value) {
        assertInt32(value);
        return this.uint32((value << 1 ^ value >> 31) >>> 0);
      }
      /**
       * Write a `sfixed64` value, a signed, fixed-length 64-bit integer.
       */
      sfixed64(value) {
        const tc = protoInt64.enc(value);
        this.ensureCapacity(8);
        const view = this.view();
        view.setInt32(this.pos, tc.lo, true);
        view.setInt32(this.pos + 4, tc.hi, true);
        this.pos += 8;
        return this;
      }
      /**
       * Write a `fixed64` value, an unsigned, fixed-length 64 bit integer.
       */
      fixed64(value) {
        const tc = protoInt64.uEnc(value);
        this.ensureCapacity(8);
        const view = this.view();
        view.setInt32(this.pos, tc.lo, true);
        view.setInt32(this.pos + 4, tc.hi, true);
        this.pos += 8;
        return this;
      }
      /**
       * Write a `int64` value, a signed 64-bit varint.
       */
      int64(value) {
        const tc = protoInt64.enc(value);
        return this.writeVarint64(tc.lo, tc.hi);
      }
      /**
       * Write a `sint64` value, a signed, zig-zag-encoded 64-bit varint.
       */
      sint64(value) {
        const tc = protoInt64.enc(value), sign = tc.hi >> 31, lo = tc.lo << 1 ^ sign, hi = (tc.hi << 1 | tc.lo >>> 31) ^ sign;
        return this.writeVarint64(lo, hi);
      }
      /**
       * Write a `uint64` value, an unsigned 64-bit varint.
       */
      uint64(value) {
        const tc = protoInt64.uEnc(value);
        return this.writeVarint64(tc.lo, tc.hi);
      }
      /**
       * Write a 64-bit varint directly into the buffer. Accepts the value as
       * split low/high 32-bit words.
       *
       * Ported from varint64write() to avoid the intermediate number[] buffer.
       * See https://github.com/protocolbuffers/protobuf/blob/8a71927d74a4ce34efe2d8769fda198f52d20d12/js/experimental/runtime/kernel/writer.js#L344
       */
      writeVarint64(lo, hi) {
        this.ensureCapacity(10);
        const buf = this.buffer;
        let pos = this.pos;
        for (let i = 0; i < 28; i = i + 7) {
          const shift = lo >>> i;
          const hasNext = !(shift >>> 7 == 0 && hi == 0);
          buf[pos++] = (hasNext ? shift | 128 : shift) & 255;
          if (!hasNext) {
            this.pos = pos;
            return this;
          }
        }
        const splitBits = lo >>> 28 & 15 | (hi & 7) << 4;
        const hasMoreBits = !(hi >> 3 == 0);
        buf[pos++] = (hasMoreBits ? splitBits | 128 : splitBits) & 255;
        if (!hasMoreBits) {
          this.pos = pos;
          return this;
        }
        for (let i = 3; i < 31; i = i + 7) {
          const shift = hi >>> i;
          const hasNext = !(shift >>> 7 == 0);
          buf[pos++] = (hasNext ? shift | 128 : shift) & 255;
          if (!hasNext) {
            this.pos = pos;
            return this;
          }
        }
        buf[pos++] = hi >>> 31 & 1;
        this.pos = pos;
        return this;
      }
    };
    INITIAL_SIZE = 128;
    DEFAULT_LEN_PREFIX_SIZE = 1;
    EMPTY_BUFFER = new Uint8Array(0);
    EMPTY_VIEW = new DataView(EMPTY_BUFFER.buffer);
    ASCII_MAX_LENGTH = 32;
    BinaryReader = class {
      constructor(buf, decodeUtf8 = getTextEncoding().decodeUtf8) {
        this.decodeUtf8 = decodeUtf8;
        this.varint64Lo = 0;
        this.varint64Hi = 0;
        this.varint64 = varint64read;
        this.uint32 = varint32read;
        this.buf = buf;
        this.len = buf.length;
        this.pos = 0;
        this.view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
      }
      /**
       * Reads a tag - field number and wire type. Tags are uint32 varints; values
       * that do not fit in uint32 are rejected.
       */
      tag() {
        const start3 = this.pos;
        const tag = this.uint32();
        const bytesRead = this.pos - start3;
        if (bytesRead > 5 || bytesRead == 5 && this.buf[this.pos - 1] > 15) {
          throw new Error("illegal tag: varint overflows uint32");
        }
        const fieldNo = tag >>> 3;
        const wireType = tag & 7;
        if (fieldNo <= 0 || wireType > 5) {
          throw new Error("illegal tag: field no " + fieldNo + " wire type " + wireType);
        }
        return [fieldNo, wireType];
      }
      /**
       * Skip one element and return the skipped data.
       *
       * When skipping StartGroup, provide the tags field number to check for
       * matching field number in the EndGroup tag. Recursion into nested groups
       * is guarded by the `recursionLimit` argument: When the limit is reached,
       * this method throws.
       */
      skip(wireType, fieldNo, recursionLimit = 100) {
        let start3 = this.pos;
        switch (wireType) {
          case WireType.Varint:
            while (this.buf[this.pos++] & 128) {
            }
            break;
          // @ts-ignore TS7029: Fallthrough case in switch -- ignore instead of expect-error for compiler settings without noFallthroughCasesInSwitch: true
          case WireType.Bit64:
            this.pos += 4;
          case WireType.Bit32:
            this.pos += 4;
            break;
          case WireType.LengthDelimited:
            let len = this.uint32();
            this.pos += len;
            break;
          case WireType.StartGroup:
            if (recursionLimit <= 0) {
              throw new Error("maximum recursion depth reached");
            }
            for (; ; ) {
              const [fn, wt] = this.tag();
              if (wt === WireType.EndGroup) {
                if (fieldNo !== void 0 && fn !== fieldNo) {
                  throw new Error("invalid end group tag");
                }
                break;
              }
              this.skip(wt, fn, recursionLimit - 1);
            }
            break;
          default:
            throw new Error("cant skip wire type " + wireType);
        }
        this.assertBounds();
        return this.buf.subarray(start3, this.pos);
      }
      /**
       * Throws error if position in byte array is out of range.
       */
      assertBounds() {
        if (this.pos > this.len)
          throw new RangeError("premature EOF");
      }
      /**
       * Read a `int32` field, a signed 32 bit varint.
       */
      int32() {
        return this.uint32() | 0;
      }
      /**
       * Read a `sint32` field, a signed, zigzag-encoded 32-bit varint.
       */
      sint32() {
        let zze = this.uint32();
        return zze >>> 1 ^ -(zze & 1);
      }
      /**
       * Read a `int64` field, a signed 64-bit varint.
       */
      int64() {
        this.varint64();
        return protoInt64.dec(this.varint64Lo, this.varint64Hi);
      }
      /**
       * Read a `uint64` field, an unsigned 64-bit varint.
       */
      uint64() {
        this.varint64();
        return protoInt64.uDec(this.varint64Lo, this.varint64Hi);
      }
      /**
       * Read a `sint64` field, a signed, zig-zag-encoded 64-bit varint.
       */
      sint64() {
        this.varint64();
        let lo = this.varint64Lo;
        let hi = this.varint64Hi;
        let s2 = -(lo & 1);
        lo = (lo >>> 1 | (hi & 1) << 31) ^ s2;
        hi = hi >>> 1 ^ s2;
        return protoInt64.dec(lo, hi);
      }
      /**
       * Read a `bool` field, a variant.
       */
      bool() {
        const b = this.buf[this.pos];
        if (b < 128) {
          this.pos++;
          return b !== 0;
        }
        this.varint64();
        return this.varint64Lo !== 0 || this.varint64Hi !== 0;
      }
      /**
       * Read a `fixed32` field, an unsigned, fixed-length 32-bit integer.
       */
      fixed32() {
        return this.view.getUint32((this.pos += 4) - 4, true);
      }
      /**
       * Read a `sfixed32` field, a signed, fixed-length 32-bit integer.
       */
      sfixed32() {
        return this.view.getInt32((this.pos += 4) - 4, true);
      }
      /**
       * Read a `fixed64` field, an unsigned, fixed-length 64 bit integer.
       */
      fixed64() {
        return protoInt64.uDec(this.sfixed32(), this.sfixed32());
      }
      /**
       * Read a `fixed64` field, a signed, fixed-length 64-bit integer.
       */
      sfixed64() {
        return protoInt64.dec(this.sfixed32(), this.sfixed32());
      }
      /**
       * Read a `float` field, 32-bit floating point number.
       */
      float() {
        return this.view.getFloat32((this.pos += 4) - 4, true);
      }
      /**
       * Read a `double` field, a 64-bit floating point number.
       */
      double() {
        return this.view.getFloat64((this.pos += 8) - 8, true);
      }
      /**
       * Read a `bytes` field, length-delimited arbitrary data.
       */
      bytes() {
        let len = this.uint32(), start3 = this.pos;
        this.pos += len;
        this.assertBounds();
        return this.buf.subarray(start3, start3 + len);
      }
      /**
       * Read a `string` field, length-delimited data converted to UTF-8 text. If
       * `strict` is true, throw on invalid UTF-8 instead of substituting U+FFFD.
       */
      string(strict) {
        const bytes4 = this.bytes();
        const len = bytes4.length;
        if (len <= ASCII_MAX_LENGTH) {
          const codes = new Array(len);
          for (let i = 0; i < len; i++) {
            const byte2 = bytes4[i];
            if (byte2 > 127) {
              return this.decodeUtf8(bytes4, strict);
            }
            codes[i] = byte2;
          }
          return String.fromCharCode.apply(String, codes);
        }
        return this.decodeUtf8(bytes4, strict);
      }
    };
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/registry.js
function createFileRegistry(...args) {
  const registry = createBaseRegistry();
  if (!args.length) {
    return registry;
  }
  if ("$typeName" in args[0] && args[0].$typeName == "google.protobuf.FileDescriptorSet") {
    for (const file of args[0].file) {
      addFile(file, registry);
    }
    return registry;
  }
  if ("$typeName" in args[0]) {
    let recurseDeps = function(file) {
      const deps = [];
      for (const protoFileName of file.dependency) {
        if (registry.getFile(protoFileName) != void 0) {
          continue;
        }
        if (seen2.has(protoFileName)) {
          continue;
        }
        const dep = resolve(protoFileName);
        if (!dep) {
          throw new Error(`Unable to resolve ${protoFileName}, imported by ${file.name}`);
        }
        if ("kind" in dep) {
          registry.addFile(dep, false, true);
        } else {
          seen2.add(dep.name);
          deps.push(dep);
        }
      }
      return deps.concat(...deps.map(recurseDeps));
    };
    const input2 = args[0];
    const resolve = args[1];
    const seen2 = /* @__PURE__ */ new Set();
    for (const file of [input2, ...recurseDeps(input2)].reverse()) {
      addFile(file, registry);
    }
  } else {
    for (const fileReg of args) {
      for (const file of fileReg.files) {
        registry.addFile(file);
      }
    }
  }
  return registry;
}
function createBaseRegistry() {
  const types = /* @__PURE__ */ new Map();
  const extendees = /* @__PURE__ */ new Map();
  const files = /* @__PURE__ */ new Map();
  return {
    kind: "registry",
    types,
    extendees,
    [Symbol.iterator]() {
      return types.values();
    },
    get files() {
      return files.values();
    },
    addFile(file, skipTypes, withDeps) {
      files.set(file.proto.name, file);
      if (!skipTypes) {
        for (const type of nestedTypes(file)) {
          this.add(type);
        }
      }
      if (withDeps) {
        for (const f of file.dependencies) {
          this.addFile(f, skipTypes, withDeps);
        }
      }
    },
    add(desc) {
      if (desc.kind == "extension") {
        let numberToExt = extendees.get(desc.extendee.typeName);
        if (!numberToExt) {
          extendees.set(
            desc.extendee.typeName,
            // biome-ignore lint/suspicious/noAssignInExpressions: no
            numberToExt = /* @__PURE__ */ new Map()
          );
        }
        numberToExt.set(desc.number, desc);
      }
      types.set(desc.typeName, desc);
    },
    get(typeName) {
      return types.get(typeName);
    },
    getFile(fileName2) {
      return files.get(fileName2);
    },
    getMessage(typeName) {
      const t = types.get(typeName);
      return (t === null || t === void 0 ? void 0 : t.kind) == "message" ? t : void 0;
    },
    getEnum(typeName) {
      const t = types.get(typeName);
      return (t === null || t === void 0 ? void 0 : t.kind) == "enum" ? t : void 0;
    },
    getExtension(typeName) {
      const t = types.get(typeName);
      return (t === null || t === void 0 ? void 0 : t.kind) == "extension" ? t : void 0;
    },
    getExtensionFor(extendee, no) {
      var _a;
      return (_a = extendees.get(extendee.typeName)) === null || _a === void 0 ? void 0 : _a.get(no);
    },
    getService(typeName) {
      const t = types.get(typeName);
      return (t === null || t === void 0 ? void 0 : t.kind) == "service" ? t : void 0;
    }
  };
}
function addFile(proto, reg) {
  var _a, _b;
  const file = {
    kind: "file",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : false,
    edition: getFileEdition(proto),
    name: proto.name.replace(/\.proto$/, ""),
    dependencies: findFileDependencies(proto, reg),
    enums: [],
    messages: [],
    extensions: [],
    services: [],
    toString() {
      return `file ${proto.name}`;
    }
  };
  const mapEntriesStore = /* @__PURE__ */ new Map();
  const mapEntries = {
    get(typeName) {
      return mapEntriesStore.get(typeName);
    },
    add(desc) {
      var _a2;
      assert(((_a2 = desc.proto.options) === null || _a2 === void 0 ? void 0 : _a2.mapEntry) === true);
      mapEntriesStore.set(desc.typeName, desc);
    }
  };
  for (const enumProto of proto.enumType) {
    addEnum(enumProto, file, void 0, reg);
  }
  for (const messageProto of proto.messageType) {
    addMessage(messageProto, file, void 0, reg, mapEntries);
  }
  for (const serviceProto of proto.service) {
    addService(serviceProto, file, reg);
  }
  addExtensions(file, reg);
  for (const mapEntry of mapEntriesStore.values()) {
    addFields(mapEntry, reg, mapEntries);
  }
  for (const message of file.messages) {
    addFields(message, reg, mapEntries);
    addExtensions(message, reg);
  }
  reg.addFile(file, true);
}
function addExtensions(desc, reg) {
  switch (desc.kind) {
    case "file":
      for (const proto of desc.proto.extension) {
        const ext = newField(proto, desc, reg);
        desc.extensions.push(ext);
        reg.add(ext);
      }
      break;
    case "message":
      for (const proto of desc.proto.extension) {
        const ext = newField(proto, desc, reg);
        desc.nestedExtensions.push(ext);
        reg.add(ext);
      }
      for (const message of desc.nestedMessages) {
        addExtensions(message, reg);
      }
      break;
  }
}
function addFields(message, reg, mapEntries) {
  const allOneofs = message.proto.oneofDecl.map((proto) => newOneof(proto, message));
  const oneofsSeen = /* @__PURE__ */ new Set();
  for (const proto of message.proto.field) {
    const oneof = findOneof(proto, allOneofs);
    const field3 = newField(proto, message, reg, oneof, mapEntries);
    message.fields.push(field3);
    message.field[field3.localName] = field3;
    if (oneof === void 0) {
      message.members.push(field3);
    } else {
      oneof.fields.push(field3);
      if (!oneofsSeen.has(oneof)) {
        oneofsSeen.add(oneof);
        message.members.push(oneof);
      }
    }
  }
  for (const oneof of allOneofs.filter((o) => oneofsSeen.has(o))) {
    message.oneofs.push(oneof);
  }
  for (const child of message.nestedMessages) {
    addFields(child, reg, mapEntries);
  }
}
function addEnum(proto, file, parent, reg) {
  var _a, _b, _c, _d, _e, _f;
  const sharedPrefix = findEnumSharedPrefix(proto.name, proto.value);
  const desc = {
    kind: "enum",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : false,
    file,
    parent,
    open: true,
    name: proto.name,
    typeName: makeTypeName(proto, parent, file),
    value: {},
    values: [],
    sharedPrefix,
    toString() {
      return `enum ${this.typeName}`;
    }
  };
  desc.open = isEnumOpen(desc);
  reg.add(desc);
  for (const p of proto.value) {
    const name = p.name;
    desc.values.push(
      // biome-ignore lint/suspicious/noAssignInExpressions: no
      desc.value[p.number] = {
        kind: "enum_value",
        proto: p,
        deprecated: (_d = (_c = p.options) === null || _c === void 0 ? void 0 : _c.deprecated) !== null && _d !== void 0 ? _d : false,
        parent: desc,
        name,
        localName: safeObjectProperty(sharedPrefix == void 0 ? name : name.substring(sharedPrefix.length)),
        number: p.number,
        jsonName: (_e = findEnumValueJsonName(p)) !== null && _e !== void 0 ? _e : name,
        toString() {
          return `enum value ${desc.typeName}.${name}`;
        }
      }
    );
  }
  ((_f = parent === null || parent === void 0 ? void 0 : parent.nestedEnums) !== null && _f !== void 0 ? _f : file.enums).push(desc);
}
function addMessage(proto, file, parent, reg, mapEntries) {
  var _a, _b, _c, _d;
  const desc = {
    kind: "message",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : false,
    file,
    parent,
    name: proto.name,
    typeName: makeTypeName(proto, parent, file),
    fields: [],
    field: {},
    oneofs: [],
    members: [],
    nestedEnums: [],
    nestedMessages: [],
    nestedExtensions: [],
    toString() {
      return `message ${this.typeName}`;
    }
  };
  if (((_c = proto.options) === null || _c === void 0 ? void 0 : _c.mapEntry) === true) {
    mapEntries.add(desc);
  } else {
    ((_d = parent === null || parent === void 0 ? void 0 : parent.nestedMessages) !== null && _d !== void 0 ? _d : file.messages).push(desc);
    reg.add(desc);
  }
  for (const enumProto of proto.enumType) {
    addEnum(enumProto, file, desc, reg);
  }
  for (const messageProto of proto.nestedType) {
    addMessage(messageProto, file, desc, reg, mapEntries);
  }
}
function addService(proto, file, reg) {
  var _a, _b;
  const desc = {
    kind: "service",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : false,
    file,
    name: proto.name,
    typeName: makeTypeName(proto, void 0, file),
    methods: [],
    method: {},
    toString() {
      return `service ${this.typeName}`;
    }
  };
  file.services.push(desc);
  reg.add(desc);
  for (const methodProto of proto.method) {
    const method = newMethod(methodProto, desc, reg);
    desc.methods.push(method);
    desc.method[method.localName] = method;
  }
}
function newMethod(proto, parent, reg) {
  var _a, _b, _c, _d;
  let methodKind;
  if (proto.clientStreaming && proto.serverStreaming) {
    methodKind = "bidi_streaming";
  } else if (proto.clientStreaming) {
    methodKind = "client_streaming";
  } else if (proto.serverStreaming) {
    methodKind = "server_streaming";
  } else {
    methodKind = "unary";
  }
  const input2 = reg.getMessage(trimLeadingDot(proto.inputType));
  const output2 = reg.getMessage(trimLeadingDot(proto.outputType));
  assert(input2, `invalid MethodDescriptorProto: input_type ${proto.inputType} not found`);
  assert(output2, `invalid MethodDescriptorProto: output_type ${proto.inputType} not found`);
  const name = proto.name;
  return {
    kind: "rpc",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : false,
    parent,
    name,
    localName: safeObjectProperty(name.length ? safeObjectProperty(name[0].toLowerCase() + name.substring(1)) : name),
    methodKind,
    input: input2,
    output: output2,
    idempotency: (_d = (_c = proto.options) === null || _c === void 0 ? void 0 : _c.idempotencyLevel) !== null && _d !== void 0 ? _d : IDEMPOTENCY_UNKNOWN,
    toString() {
      return `rpc ${parent.typeName}.${name}`;
    }
  };
}
function newOneof(proto, parent) {
  return {
    kind: "oneof",
    proto,
    deprecated: false,
    parent,
    fields: [],
    name: proto.name,
    localName: safeObjectProperty(protoCamelCase(proto.name)),
    toString() {
      return `oneof ${parent.typeName}.${this.name}`;
    }
  };
}
function newField(proto, parentOrFile, reg, oneof, mapEntries) {
  var _a, _b, _c;
  const isExtension = mapEntries === void 0;
  const field3 = {
    kind: "field",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : false,
    name: proto.name,
    number: proto.number,
    scalar: void 0,
    message: void 0,
    enum: void 0,
    presence: getFieldPresence(proto, oneof, isExtension, parentOrFile),
    utf8Validation: isUtf8Validated(proto, parentOrFile),
    listKind: void 0,
    mapKind: void 0,
    mapKey: void 0,
    delimitedEncoding: void 0,
    packed: void 0,
    longAsString: false,
    getDefaultValue: void 0
  };
  let toStr;
  if (isExtension) {
    const file = parentOrFile.kind == "file" ? parentOrFile : parentOrFile.file;
    const parent = parentOrFile.kind == "file" ? void 0 : parentOrFile;
    const typeName = makeTypeName(proto, parent, file);
    field3.kind = "extension";
    field3.file = file;
    field3.parent = parent;
    field3.oneof = void 0;
    field3.typeName = typeName;
    field3.jsonName = `[${typeName}]`;
    toStr = () => `extension ${typeName}`;
    const extendee = reg.getMessage(trimLeadingDot(proto.extendee));
    assert(extendee, `invalid FieldDescriptorProto: extendee ${proto.extendee} not found`);
    field3.extendee = extendee;
  } else {
    const parent = parentOrFile;
    assert(parent.kind == "message");
    field3.parent = parent;
    field3.oneof = oneof;
    field3.localName = oneof ? protoCamelCase(proto.name) : safeObjectProperty(protoCamelCase(proto.name));
    field3.jsonName = proto.jsonName;
    toStr = () => `field ${parent.typeName}.${proto.name}`;
  }
  Object.defineProperty(field3, "toString", {
    value: toStr,
    writable: true,
    enumerable: true,
    configurable: true
  });
  const label = proto.label;
  const type = proto.type;
  const jstype = (_c = proto.options) === null || _c === void 0 ? void 0 : _c.jstype;
  if (label === LABEL_REPEATED) {
    const mapEntry = type == TYPE_MESSAGE ? mapEntries === null || mapEntries === void 0 ? void 0 : mapEntries.get(trimLeadingDot(proto.typeName)) : void 0;
    if (mapEntry) {
      field3.fieldKind = "map";
      const { key: key4, value } = findMapEntryFields(mapEntry);
      field3.mapKey = key4.scalar;
      field3.mapKind = value.fieldKind;
      field3.message = value.message;
      field3.delimitedEncoding = false;
      field3.enum = value.enum;
      field3.scalar = value.scalar;
      return field3;
    }
    field3.fieldKind = "list";
    switch (type) {
      case TYPE_MESSAGE:
      case TYPE_GROUP:
        field3.listKind = "message";
        field3.message = reg.getMessage(trimLeadingDot(proto.typeName));
        assert(field3.message);
        field3.delimitedEncoding = isDelimitedEncoding(proto, parentOrFile);
        break;
      case TYPE_ENUM:
        field3.listKind = "enum";
        field3.enum = reg.getEnum(trimLeadingDot(proto.typeName));
        assert(field3.enum);
        break;
      default:
        field3.listKind = "scalar";
        field3.scalar = type;
        field3.longAsString = jstype == JS_STRING;
        break;
    }
    field3.packed = isPackedField(proto, parentOrFile);
    return field3;
  }
  switch (type) {
    case TYPE_MESSAGE:
    case TYPE_GROUP:
      field3.fieldKind = "message";
      field3.message = reg.getMessage(trimLeadingDot(proto.typeName));
      assert(field3.message, `invalid FieldDescriptorProto: type_name ${proto.typeName} not found`);
      field3.delimitedEncoding = isDelimitedEncoding(proto, parentOrFile);
      field3.getDefaultValue = () => void 0;
      break;
    case TYPE_ENUM: {
      const enumeration = reg.getEnum(trimLeadingDot(proto.typeName));
      assert(enumeration !== void 0, `invalid FieldDescriptorProto: type_name ${proto.typeName} not found`);
      field3.fieldKind = "enum";
      field3.enum = reg.getEnum(trimLeadingDot(proto.typeName));
      field3.getDefaultValue = () => {
        return unsafeIsSetExplicit(proto, "defaultValue") ? parseTextFormatEnumValue(enumeration, proto.defaultValue) : void 0;
      };
      break;
    }
    default: {
      field3.fieldKind = "scalar";
      field3.scalar = type;
      field3.longAsString = jstype == JS_STRING;
      field3.getDefaultValue = () => {
        return unsafeIsSetExplicit(proto, "defaultValue") ? parseTextFormatScalarValue(type, proto.defaultValue) : void 0;
      };
      break;
    }
  }
  return field3;
}
function getFileEdition(proto) {
  switch (proto.syntax) {
    case "":
    case "proto2":
      return EDITION_PROTO2;
    case "proto3":
      return EDITION_PROTO3;
    case "editions":
      if (proto.edition === EDITION_UNSTABLE) {
        return maximumEdition;
      }
      if (proto.edition in featureDefaults) {
        return proto.edition;
      }
      throw new Error(`${proto.name}: unsupported edition`);
    default:
      throw new Error(`${proto.name}: unsupported syntax "${proto.syntax}"`);
  }
}
function findFileDependencies(proto, reg) {
  return proto.dependency.map((wantName) => {
    const dep = reg.getFile(wantName);
    if (!dep) {
      throw new Error(`Cannot find ${wantName}, imported by ${proto.name}`);
    }
    return dep;
  });
}
function findEnumSharedPrefix(enumName2, values) {
  const prefix2 = camelToSnakeCase(enumName2) + "_";
  for (const value of values) {
    if (!value.name.toLowerCase().startsWith(prefix2)) {
      return void 0;
    }
    const shortName = value.name.substring(prefix2.length);
    if (shortName.length == 0) {
      return void 0;
    }
    if (/^\d/.test(shortName)) {
      return void 0;
    }
  }
  return prefix2;
}
function findEnumValueJsonName(proto) {
  var _a, _b;
  const extensionNumber = 998;
  const fieldNumber = 1;
  let jsonName;
  for (const uf of (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.$unknown) !== null && _b !== void 0 ? _b : []) {
    if (uf.no !== extensionNumber || uf.wireType !== WireType.LengthDelimited) {
      continue;
    }
    const reader = new BinaryReader(new BinaryReader(uf.data).bytes());
    while (reader.pos < reader.len) {
      const [no, wireType] = reader.tag();
      if (no === fieldNumber && wireType === WireType.LengthDelimited) {
        jsonName = reader.string();
      } else {
        reader.skip(wireType, no);
      }
    }
  }
  return jsonName;
}
function camelToSnakeCase(camel) {
  return (camel.substring(0, 1) + camel.substring(1).replace(/[A-Z]/g, (c) => "_" + c)).toLowerCase();
}
function makeTypeName(proto, parent, file) {
  let typeName;
  if (parent) {
    typeName = `${parent.typeName}.${proto.name}`;
  } else if (file.proto.package.length > 0) {
    typeName = `${file.proto.package}.${proto.name}`;
  } else {
    typeName = `${proto.name}`;
  }
  return typeName;
}
function trimLeadingDot(typeName) {
  return typeName.startsWith(".") ? typeName.substring(1) : typeName;
}
function findOneof(proto, allOneofs) {
  if (!unsafeIsSetExplicit(proto, "oneofIndex")) {
    return void 0;
  }
  if (proto.proto3Optional) {
    return void 0;
  }
  const oneof = allOneofs[proto.oneofIndex];
  assert(oneof, `invalid FieldDescriptorProto: oneof #${proto.oneofIndex} for field #${proto.number} not found`);
  return oneof;
}
function getFieldPresence(proto, oneof, isExtension, parent) {
  if (proto.label == LABEL_REQUIRED) {
    return LEGACY_REQUIRED;
  }
  if (proto.label == LABEL_REPEATED) {
    return IMPLICIT2;
  }
  if (!!oneof || proto.proto3Optional) {
    return EXPLICIT;
  }
  if (isExtension) {
    return EXPLICIT;
  }
  const resolved = resolveFeature("fieldPresence", { proto, parent });
  if (resolved == IMPLICIT2 && (proto.type == TYPE_MESSAGE || proto.type == TYPE_GROUP)) {
    return EXPLICIT;
  }
  return resolved;
}
function isPackedField(proto, parent) {
  if (proto.label != LABEL_REPEATED) {
    return false;
  }
  switch (proto.type) {
    case TYPE_STRING:
    case TYPE_BYTES:
    case TYPE_GROUP:
    case TYPE_MESSAGE:
      return false;
  }
  const o = proto.options;
  if (o && unsafeIsSetExplicit(o, "packed")) {
    return o.packed;
  }
  return PACKED == resolveFeature("repeatedFieldEncoding", {
    proto,
    parent
  });
}
function findMapEntryFields(mapEntry) {
  const key4 = mapEntry.fields.find((f) => f.number === 1);
  const value = mapEntry.fields.find((f) => f.number === 2);
  assert(key4 && key4.fieldKind == "scalar" && key4.scalar != ScalarType.BYTES && key4.scalar != ScalarType.FLOAT && key4.scalar != ScalarType.DOUBLE && value && value.fieldKind != "list" && value.fieldKind != "map");
  return { key: key4, value };
}
function isEnumOpen(desc) {
  var _a;
  return OPEN == resolveFeature("enumType", {
    proto: desc.proto,
    parent: (_a = desc.parent) !== null && _a !== void 0 ? _a : desc.file
  });
}
function isDelimitedEncoding(proto, parent) {
  if (proto.type == TYPE_GROUP) {
    return true;
  }
  return DELIMITED == resolveFeature("messageEncoding", {
    proto,
    parent
  });
}
function isUtf8Validated(proto, parent) {
  return VERIFY == resolveFeature("utf8Validation", {
    proto,
    parent
  });
}
function resolveFeature(name, ref) {
  var _a, _b;
  const featureSet = (_a = ref.proto.options) === null || _a === void 0 ? void 0 : _a.features;
  if (featureSet) {
    const val = featureSet[name];
    if (val != 0) {
      return val;
    }
  }
  if ("kind" in ref) {
    if (ref.kind == "message") {
      return resolveFeature(name, (_b = ref.parent) !== null && _b !== void 0 ? _b : ref.file);
    }
    const editionDefaults = featureDefaults[ref.edition];
    if (!editionDefaults) {
      throw new Error(`feature default for edition ${ref.edition} not found`);
    }
    return editionDefaults[name];
  }
  return resolveFeature(name, ref.parent);
}
function assert(condition, msg) {
  if (!condition) {
    throw new Error(msg);
  }
}
var EDITION_PROTO2, EDITION_PROTO3, EDITION_UNSTABLE, TYPE_STRING, TYPE_GROUP, TYPE_MESSAGE, TYPE_BYTES, TYPE_ENUM, LABEL_REPEATED, LABEL_REQUIRED, JS_STRING, IDEMPOTENCY_UNKNOWN, EXPLICIT, IMPLICIT2, LEGACY_REQUIRED, PACKED, DELIMITED, OPEN, VERIFY, maximumEdition, featureDefaults;
var init_registry = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/registry.js"() {
    init_descriptors();
    init_text_format();
    init_nested_types();
    init_unsafe();
    init_names();
    init_binary_encoding();
    EDITION_PROTO2 = 998;
    EDITION_PROTO3 = 999;
    EDITION_UNSTABLE = 9999;
    TYPE_STRING = 9;
    TYPE_GROUP = 10;
    TYPE_MESSAGE = 11;
    TYPE_BYTES = 12;
    TYPE_ENUM = 14;
    LABEL_REPEATED = 3;
    LABEL_REQUIRED = 2;
    JS_STRING = 1;
    IDEMPOTENCY_UNKNOWN = 0;
    EXPLICIT = 1;
    IMPLICIT2 = 2;
    LEGACY_REQUIRED = 3;
    PACKED = 1;
    DELIMITED = 2;
    OPEN = 1;
    VERIFY = 2;
    maximumEdition = 1002;
    featureDefaults = {
      // EDITION_PROTO2
      998: {
        fieldPresence: 1,
        // EXPLICIT,
        enumType: 2,
        // CLOSED,
        repeatedFieldEncoding: 2,
        // EXPANDED,
        utf8Validation: 3,
        // NONE,
        messageEncoding: 1,
        // LENGTH_PREFIXED,
        jsonFormat: 2,
        // LEGACY_BEST_EFFORT,
        enforceNamingStyle: 2,
        // STYLE_LEGACY,
        defaultSymbolVisibility: 1,
        // EXPORT_ALL,
        enforceProtoLimits: 1
        // LEGACY_NO_EXPLICIT_LIMITS,
      },
      // EDITION_PROTO3
      999: {
        fieldPresence: 2,
        // IMPLICIT,
        enumType: 1,
        // OPEN,
        repeatedFieldEncoding: 1,
        // PACKED,
        utf8Validation: 2,
        // VERIFY,
        messageEncoding: 1,
        // LENGTH_PREFIXED,
        jsonFormat: 1,
        // ALLOW,
        enforceNamingStyle: 2,
        // STYLE_LEGACY,
        defaultSymbolVisibility: 1,
        // EXPORT_ALL,
        enforceProtoLimits: 1
        // LEGACY_NO_EXPLICIT_LIMITS,
      },
      // EDITION_2023
      1e3: {
        fieldPresence: 1,
        // EXPLICIT,
        enumType: 1,
        // OPEN,
        repeatedFieldEncoding: 1,
        // PACKED,
        utf8Validation: 2,
        // VERIFY,
        messageEncoding: 1,
        // LENGTH_PREFIXED,
        jsonFormat: 1,
        // ALLOW,
        enforceNamingStyle: 2,
        // STYLE_LEGACY,
        defaultSymbolVisibility: 1,
        // EXPORT_ALL,
        enforceProtoLimits: 1
        // LEGACY_NO_EXPLICIT_LIMITS,
      },
      // EDITION_2024
      1001: {
        fieldPresence: 1,
        // EXPLICIT,
        enumType: 1,
        // OPEN,
        repeatedFieldEncoding: 1,
        // PACKED,
        utf8Validation: 2,
        // VERIFY,
        messageEncoding: 1,
        // LENGTH_PREFIXED,
        jsonFormat: 1,
        // ALLOW,
        enforceNamingStyle: 1,
        // STYLE2024,
        defaultSymbolVisibility: 2,
        // EXPORT_TOP_LEVEL,
        enforceProtoLimits: 1
        // LEGACY_NO_EXPLICIT_LIMITS,
      },
      // EDITION_2026
      1002: {
        fieldPresence: 1,
        // EXPLICIT,
        enumType: 1,
        // OPEN,
        repeatedFieldEncoding: 1,
        // PACKED,
        utf8Validation: 2,
        // VERIFY,
        messageEncoding: 1,
        // LENGTH_PREFIXED,
        jsonFormat: 1,
        // ALLOW,
        enforceNamingStyle: 3,
        // STYLE2026,
        defaultSymbolVisibility: 4,
        // STRICT,
        enforceProtoLimits: 2
        // PROTO_LIMITS2026,
      }
    };
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/boot.js
function boot(boot2) {
  const root = bootFileDescriptorProto(boot2);
  root.messageType.forEach(restoreJsonNames);
  const reg = createFileRegistry(root, () => void 0);
  return reg.getFile(root.name);
}
function bootFileDescriptorProto(init18) {
  const proto = /* @__PURE__ */ Object.create({
    syntax: "",
    edition: 0
  });
  return Object.assign(proto, Object.assign(Object.assign({ $typeName: "google.protobuf.FileDescriptorProto", dependency: [], publicDependency: [], weakDependency: [], optionDependency: [], service: [], extension: [] }, init18), { messageType: init18.messageType.map(bootDescriptorProto), enumType: init18.enumType.map(bootEnumDescriptorProto) }));
}
function bootDescriptorProto(init18) {
  var _a, _b, _c, _d, _e, _f, _g, _h;
  const proto = /* @__PURE__ */ Object.create({
    visibility: 0
  });
  return Object.assign(proto, {
    $typeName: "google.protobuf.DescriptorProto",
    name: init18.name,
    field: (_b = (_a = init18.field) === null || _a === void 0 ? void 0 : _a.map(bootFieldDescriptorProto)) !== null && _b !== void 0 ? _b : [],
    extension: [],
    nestedType: (_d = (_c = init18.nestedType) === null || _c === void 0 ? void 0 : _c.map(bootDescriptorProto)) !== null && _d !== void 0 ? _d : [],
    enumType: (_f = (_e = init18.enumType) === null || _e === void 0 ? void 0 : _e.map(bootEnumDescriptorProto)) !== null && _f !== void 0 ? _f : [],
    extensionRange: (_h = (_g = init18.extensionRange) === null || _g === void 0 ? void 0 : _g.map((e) => Object.assign({ $typeName: "google.protobuf.DescriptorProto.ExtensionRange" }, e))) !== null && _h !== void 0 ? _h : [],
    oneofDecl: [],
    reservedRange: [],
    reservedName: []
  });
}
function bootFieldDescriptorProto(init18) {
  const proto = /* @__PURE__ */ Object.create({
    label: 1,
    typeName: "",
    extendee: "",
    defaultValue: "",
    oneofIndex: 0,
    jsonName: "",
    proto3Optional: false
  });
  return Object.assign(proto, Object.assign(Object.assign({ $typeName: "google.protobuf.FieldDescriptorProto" }, init18), { options: init18.options ? bootFieldOptions(init18.options) : void 0 }));
}
function bootFieldOptions(init18) {
  var _a, _b, _c;
  const proto = /* @__PURE__ */ Object.create({
    ctype: 0,
    packed: false,
    jstype: 0,
    lazy: false,
    unverifiedLazy: false,
    deprecated: false,
    weak: false,
    debugRedact: false,
    retention: 0
  });
  return Object.assign(proto, Object.assign(Object.assign({ $typeName: "google.protobuf.FieldOptions" }, init18), { targets: (_a = init18.targets) !== null && _a !== void 0 ? _a : [], editionDefaults: (_c = (_b = init18.editionDefaults) === null || _b === void 0 ? void 0 : _b.map((e) => Object.assign({ $typeName: "google.protobuf.FieldOptions.EditionDefault" }, e))) !== null && _c !== void 0 ? _c : [], uninterpretedOption: [] }));
}
function bootEnumDescriptorProto(init18) {
  const proto = /* @__PURE__ */ Object.create({
    visibility: 0
  });
  return Object.assign(proto, {
    $typeName: "google.protobuf.EnumDescriptorProto",
    name: init18.name,
    reservedName: [],
    reservedRange: [],
    value: init18.value.map((e) => Object.assign({ $typeName: "google.protobuf.EnumValueDescriptorProto" }, e))
  });
}
var init_boot = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/boot.js"() {
    init_restore_json_names();
    init_registry();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/fields.js
var init_fields = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/fields.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/base64-encoding.js
function base64Decode(base64Str) {
  const len = base64Str.length;
  let size2 = len - (len + 3 >> 2);
  if ((len & 3) == 0 && base64Str[len - 1] == "=") {
    size2 -= base64Str[len - 2] == "=" ? 2 : 1;
  }
  const bytes4 = new Uint8Array(size2);
  let written3 = -1;
  if (nativeSetFromBase64) {
    try {
      const result2 = nativeSetFromBase64.call(bytes4, base64Str);
      if (result2.read == len) {
        written3 = result2.written;
      }
    } catch (_a) {
    }
  }
  if (written3 < 0) {
    written3 = setFromBase64(bytes4, base64Str);
  }
  return written3 == size2 ? bytes4 : bytes4.subarray(0, written3);
}
function setFromBase64(bytes4, base64Str) {
  const table2 = getDecodeTable();
  let bytePos = 0, groupPos = 0, b, p = 0;
  for (let i = 0; i < base64Str.length; i++) {
    b = table2[base64Str.charCodeAt(i)];
    if (b === void 0) {
      switch (base64Str[i]) {
        // @ts-ignore TS7029: Fallthrough case in switch -- ignore instead of expect-error for compiler settings without noFallthroughCasesInSwitch: true
        case "=":
          groupPos = 0;
        // reset state when padding found
        case "\n":
        case "\r":
        case "	":
        case " ":
          continue;
        // skip white-space, and padding
        default:
          throw Error("invalid base64 string");
      }
    }
    switch (groupPos) {
      case 0:
        p = b;
        groupPos = 1;
        break;
      case 1:
        bytes4[bytePos++] = p << 2 | (b & 48) >> 4;
        p = b;
        groupPos = 2;
        break;
      case 2:
        bytes4[bytePos++] = (p & 15) << 4 | (b & 60) >> 2;
        p = b;
        groupPos = 3;
        break;
      case 3:
        bytes4[bytePos++] = (p & 3) << 6 | b;
        groupPos = 0;
        break;
    }
  }
  if (groupPos == 1)
    throw Error("invalid base64 string");
  return bytePos;
}
function base64Encode(bytes4, encoding = "std") {
  if (nativeToBase64) {
    return nativeToBase64.call(bytes4, toBase64OptionsMap[encoding]);
  }
  const table2 = getEncodeTable(encoding);
  const pad = encoding == "std";
  let base64 = "", groupPos = 0, b, p = 0;
  for (let i = 0; i < bytes4.length; i++) {
    b = bytes4[i];
    switch (groupPos) {
      case 0:
        base64 += table2[b >> 2];
        p = (b & 3) << 4;
        groupPos = 1;
        break;
      case 1:
        base64 += table2[p | b >> 4];
        p = (b & 15) << 2;
        groupPos = 2;
        break;
      case 2:
        base64 += table2[p | b >> 6];
        base64 += table2[b & 63];
        groupPos = 0;
        break;
    }
  }
  if (groupPos) {
    base64 += table2[p];
    if (pad) {
      base64 += "=";
      if (groupPos == 1)
        base64 += "=";
    }
  }
  return base64;
}
function getEncodeTable(encoding) {
  if (!encodeTableStd) {
    encodeTableStd = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".split("");
    encodeTableUrl = encodeTableStd.slice(0, -2).concat("-", "_");
  }
  return encoding == "url" ? (
    // biome-ignore lint/style/noNonNullAssertion: TS fails to narrow down
    encodeTableUrl
  ) : encodeTableStd;
}
function getDecodeTable() {
  if (!decodeTable) {
    decodeTable = [];
    const encodeTable = getEncodeTable("std");
    for (let i = 0; i < encodeTable.length; i++)
      decodeTable[encodeTable[i].charCodeAt(0)] = i;
    decodeTable["-".charCodeAt(0)] = encodeTable.indexOf("+");
    decodeTable["_".charCodeAt(0)] = encodeTable.indexOf("/");
  }
  return decodeTable;
}
var nativeSetFromBase64, nativeToBase64, toBase64OptionsMap, encodeTableStd, encodeTableUrl, decodeTable;
var init_base64_encoding = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/base64-encoding.js"() {
    nativeSetFromBase64 = Uint8Array.prototype.setFromBase64;
    nativeToBase64 = Uint8Array.prototype.toBase64;
    toBase64OptionsMap = {
      std: { alphabet: "base64", omitPadding: false },
      std_raw: { alphabet: "base64", omitPadding: true },
      url: { alphabet: "base64url", omitPadding: true }
    };
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/error.js
function isFieldError(arg) {
  return arg instanceof Error && errorNames.includes(arg.name) && "field" in arg && typeof arg.field == "function";
}
var errorNames, FieldError;
var init_error = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/error.js"() {
    errorNames = [
      "FieldValueInvalidError",
      "FieldListRangeError",
      "ForeignFieldError"
    ];
    FieldError = class extends Error {
      constructor(fieldOrOneof, message, name = "FieldValueInvalidError") {
        super(message);
        this.name = name;
        this.field = () => fieldOrOneof;
      }
    };
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/is-message.js
function isMessage(arg, schema) {
  const isMessage2 = arg !== null && typeof arg == "object" && "$typeName" in arg && typeof arg.$typeName == "string";
  if (!isMessage2) {
    return false;
  }
  if (schema === void 0) {
    return true;
  }
  return schema.typeName === arg.$typeName;
}
var init_is_message = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/is-message.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/guard.js
function isObject(arg) {
  return arg !== null && typeof arg == "object" && !Array.isArray(arg);
}
function isReflectList(arg, field3) {
  var _a, _b, _c, _d;
  if (isObject(arg) && unsafeLocal in arg && "add" in arg && "field" in arg && typeof arg.field == "function") {
    if (field3 !== void 0) {
      const a = field3;
      const b = arg.field();
      return a.listKind == b.listKind && a.scalar === b.scalar && ((_a = a.message) === null || _a === void 0 ? void 0 : _a.typeName) === ((_b = b.message) === null || _b === void 0 ? void 0 : _b.typeName) && ((_c = a.enum) === null || _c === void 0 ? void 0 : _c.typeName) === ((_d = b.enum) === null || _d === void 0 ? void 0 : _d.typeName);
    }
    return true;
  }
  return false;
}
function isReflectMap(arg, field3) {
  var _a, _b, _c, _d;
  if (isObject(arg) && unsafeLocal in arg && "has" in arg && "field" in arg && typeof arg.field == "function") {
    if (field3 !== void 0) {
      const a = field3, b = arg.field();
      return a.mapKey === b.mapKey && a.mapKind == b.mapKind && a.scalar === b.scalar && ((_a = a.message) === null || _a === void 0 ? void 0 : _a.typeName) === ((_b = b.message) === null || _b === void 0 ? void 0 : _b.typeName) && ((_c = a.enum) === null || _c === void 0 ? void 0 : _c.typeName) === ((_d = b.enum) === null || _d === void 0 ? void 0 : _d.typeName);
    }
    return true;
  }
  return false;
}
function isReflectMessage(arg, messageDesc2) {
  return isObject(arg) && unsafeLocal in arg && "desc" in arg && isObject(arg.desc) && arg.desc.kind === "message" && (messageDesc2 === void 0 || arg.desc.typeName == messageDesc2.typeName);
}
var init_guard = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/guard.js"() {
    init_unsafe();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/wrappers.js
function isWrapper(arg) {
  return isWrapperTypeName(arg.$typeName);
}
function isWrapperDesc(messageDesc2) {
  const f = messageDesc2.fields[0];
  return isWrapperTypeName(messageDesc2.typeName) && f !== void 0 && f.fieldKind == "scalar" && f.name == "value" && f.number == 1;
}
function hasCustomJsonRepresentation(desc) {
  switch (desc.typeName) {
    case "google.protobuf.Any":
    case "google.protobuf.Timestamp":
    case "google.protobuf.Duration":
    case "google.protobuf.FieldMask":
    case "google.protobuf.Struct":
    case "google.protobuf.Value":
    case "google.protobuf.ListValue":
      return true;
    default:
      return isWrapperDesc(desc);
  }
}
function isWrapperTypeName(name) {
  return wrapperTypeNames.has(name);
}
var wrapperTypeNames;
var init_wrappers = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/wrappers.js"() {
    wrapperTypeNames = /* @__PURE__ */ new Set([
      "google.protobuf.DoubleValue",
      "google.protobuf.FloatValue",
      "google.protobuf.Int64Value",
      "google.protobuf.UInt64Value",
      "google.protobuf.Int32Value",
      "google.protobuf.UInt32Value",
      "google.protobuf.BoolValue",
      "google.protobuf.StringValue",
      "google.protobuf.BytesValue"
    ]);
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/create.js
function create(schema, init18) {
  if (isMessage(init18, schema)) {
    return init18;
  }
  return compiledCreate(schema)(init18);
}
function compiledCreate(desc) {
  let compiled = compiledCreates.get(desc);
  if (compiled === void 0) {
    compiled = compileCreate(desc);
    compiledCreates.set(desc, compiled);
  }
  return compiled;
}
function compileCreate(desc) {
  const typeName = desc.typeName;
  const { properties, prototype } = compileInitMessage(desc);
  return (init18) => {
    let message;
    if (prototype !== void 0) {
      message = Object.create(prototype);
      message.$typeName = typeName;
    } else {
      message = { $typeName: typeName };
    }
    for (let i = 0; i < properties.length; i++) {
      const property = properties[i];
      const name = property.name;
      const initValue = init18 === null || init18 === void 0 ? void 0 : init18[name];
      switch (property.kind) {
        case INIT_SINGULAR:
          if (initValue != null) {
            message[name] = property.convert !== void 0 ? property.convert(initValue) : initValue;
          } else if (property.constant !== void 0) {
            message[name] = property.constant;
          }
          break;
        case INIT_LIST:
          message[name] = property.convert !== void 0 && Array.isArray(initValue) ? initValue.map(property.convert) : initValue !== null && initValue !== void 0 ? initValue : [];
          break;
        case INIT_MAP:
          if (property.convert === void 0 || !isObject(initValue)) {
            message[name] = initValue !== null && initValue !== void 0 ? initValue : {};
          } else {
            const converted = {};
            const keys = Object.keys(initValue);
            for (let k = 0; k < keys.length; k++) {
              setOwn(converted, keys[k], property.convert(initValue[keys[k]]));
            }
            message[name] = converted;
          }
          break;
        case INIT_ONEOF: {
          const oneofValue = initValue;
          if ((oneofValue === null || oneofValue === void 0 ? void 0 : oneofValue.case) != null) {
            const convert = property.convert.get(oneofValue.case);
            if (convert !== void 0) {
              message[name] = {
                case: oneofValue.case,
                value: convert(oneofValue.value)
              };
              break;
            }
          }
          message[name] = { case: void 0 };
          break;
        }
      }
    }
    return message;
  };
}
function compileInitMessage(desc) {
  var _a, _b;
  const properties = [];
  const prototype = {};
  const usePrototype = needsPrototypeChain(desc);
  for (const member of desc.members) {
    const name = member.localName;
    if (member.kind == "oneof") {
      properties.push({
        name,
        kind: INIT_ONEOF,
        constant: void 0,
        convert: compileConvertOneof(member)
      });
      continue;
    }
    switch (member.fieldKind) {
      case "message": {
        properties.push({
          name,
          kind: INIT_SINGULAR,
          constant: void 0,
          convert: compileConvertMessage(member)
        });
        break;
      }
      case "list": {
        properties.push({
          name,
          kind: INIT_LIST,
          constant: void 0,
          convert: member.listKind == "message" ? (_a = compileConvertMessage(member)) !== null && _a !== void 0 ? _a : ((value) => value) : member.scalar == ScalarType.BYTES ? toU8Arr : void 0
        });
        break;
      }
      case "map": {
        properties.push({
          name,
          kind: INIT_MAP,
          constant: void 0,
          convert: member.mapKind == "message" ? (_b = compileConvertMessage(member)) !== null && _b !== void 0 ? _b : ((value) => value) : member.scalar == ScalarType.BYTES ? toU8Arr : void 0
        });
        break;
      }
      default: {
        const zeroValue = createZeroValue(member);
        properties.push({
          name,
          kind: INIT_SINGULAR,
          constant: member.presence == IMPLICIT3 ? zeroValue : void 0,
          convert: member.fieldKind == "scalar" && member.scalar == ScalarType.BYTES ? toU8Arr : void 0
        });
        if (usePrototype) {
          prototype[name] = zeroValue;
        }
        break;
      }
    }
  }
  return {
    properties,
    prototype: usePrototype ? prototype : void 0
  };
}
function compileConvertOneof(oneof) {
  const converters = /* @__PURE__ */ new Map();
  for (const field3 of oneof.fields) {
    let convert;
    if (field3.fieldKind == "message") {
      convert = compileConvertMessage(field3);
    } else if (field3.fieldKind == "scalar" && field3.scalar == ScalarType.BYTES) {
      convert = toU8Arr;
    }
    converters.set(field3.localName, convert !== null && convert !== void 0 ? convert : ((value) => value));
  }
  return converters;
}
function compileConvertMessage(field3) {
  if (field3.fieldKind == "message" && !field3.oneof && isWrapperDesc(field3.message)) {
    return field3.message.fields[0].scalar == ScalarType.BYTES ? toU8Arr : void 0;
  }
  if (field3.message.typeName == "google.protobuf.Struct" && field3.parent.typeName !== "google.protobuf.Value") {
    return void 0;
  }
  const messageDesc2 = field3.message;
  let compiled;
  return (value) => {
    if (!isObject(value) || isMessage(value, messageDesc2)) {
      return value;
    }
    compiled !== null && compiled !== void 0 ? compiled : compiled = compiledCreate(messageDesc2);
    return compiled(value);
  };
}
function toU8Arr(value) {
  return Array.isArray(value) ? new Uint8Array(value) : value;
}
function needsPrototypeChain(desc) {
  switch (desc.file.edition) {
    case EDITION_PROTO32:
      return false;
    case EDITION_PROTO22:
      return true;
    default:
      return desc.fields.some((f) => f.presence != IMPLICIT3 && f.fieldKind != "message" && !f.oneof);
  }
}
function createZeroValue(field3) {
  const defaultValue = field3.getDefaultValue();
  if (defaultValue !== void 0) {
    return field3.fieldKind == "scalar" && field3.longAsString ? defaultValue.toString() : defaultValue;
  }
  return field3.fieldKind == "scalar" ? scalarZeroValue(field3.scalar, field3.longAsString) : field3.enum.values[0].number;
}
var EDITION_PROTO32, EDITION_PROTO22, IMPLICIT3, compiledCreates, INIT_SINGULAR, INIT_LIST, INIT_MAP, INIT_ONEOF;
var init_create = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/create.js"() {
    init_is_message();
    init_descriptors();
    init_scalar();
    init_guard();
    init_unsafe();
    init_wrappers();
    EDITION_PROTO32 = 999;
    EDITION_PROTO22 = 998;
    IMPLICIT3 = 2;
    compiledCreates = /* @__PURE__ */ new WeakMap();
    INIT_SINGULAR = 0;
    INIT_LIST = 1;
    INIT_MAP = 2;
    INIT_ONEOF = 3;
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/message.js
function localMessageMapper(field3) {
  if (usesJsonRepresentation(field3)) {
    return {
      toMessage: (local) => wktStructToReflect(local),
      toLocal: (message) => wktStructToLocal(message)
    };
  }
  if (field3.fieldKind == "message" && !field3.oneof && isWrapperDesc(field3.message)) {
    const wrapperDesc = field3.message;
    const valueLocalName = wrapperDesc.fields[0].localName;
    return {
      toMessage: (local) => {
        const message = create(wrapperDesc);
        if (local !== void 0) {
          message[valueLocalName] = local;
        }
        return message;
      },
      toLocal: (message) => message[valueLocalName]
    };
  }
  const childDesc = field3.message;
  return {
    toMessage: (local) => local === void 0 ? create(childDesc) : local,
    toLocal: (message) => message
  };
}
function usesJsonRepresentation(field3) {
  return field3.message.typeName == "google.protobuf.Struct" && field3.parent.typeName != "google.protobuf.Value";
}
function wktStructToReflect(json) {
  const struct = {
    $typeName: "google.protobuf.Struct",
    fields: {}
  };
  if (isObject(json)) {
    for (const k of Object.keys(json)) {
      setOwn(struct.fields, k, wktValueToReflect(json[k]));
    }
  }
  return struct;
}
function wktStructToLocal(val) {
  const json = {};
  for (const k of Object.keys(val.fields)) {
    setOwn(json, k, wktValueToLocal(val.fields[k]));
  }
  return json;
}
function wktValueToLocal(val) {
  switch (val.kind.case) {
    case "structValue":
      return wktStructToLocal(val.kind.value);
    case "listValue":
      return val.kind.value.values.map(wktValueToLocal);
    case "nullValue":
    case void 0:
      return null;
    default:
      return val.kind.value;
  }
}
function wktValueToReflect(json) {
  const value = {
    $typeName: "google.protobuf.Value",
    kind: { case: void 0 }
  };
  switch (typeof json) {
    case "number":
      value.kind = { case: "numberValue", value: json };
      break;
    case "string":
      value.kind = { case: "stringValue", value: json };
      break;
    case "boolean":
      value.kind = { case: "boolValue", value: json };
      break;
    case "object":
      if (json === null) {
        value.kind = { case: "nullValue", value: NULL_VALUE };
      } else if (Array.isArray(json)) {
        const listValue = {
          $typeName: "google.protobuf.ListValue",
          values: []
        };
        if (Array.isArray(json)) {
          for (const e of json) {
            listValue.values.push(wktValueToReflect(e));
          }
        }
        value.kind = {
          case: "listValue",
          value: listValue
        };
      } else {
        value.kind = {
          case: "structValue",
          value: wktStructToReflect(json)
        };
      }
      break;
  }
  return value;
}
var NULL_VALUE;
var init_message = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/message.js"() {
    init_create();
    init_guard();
    init_unsafe();
    init_wrappers();
    NULL_VALUE = 0;
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/to-binary.js
function makeWriteOptions(options2) {
  return options2 ? Object.assign(Object.assign({}, writeDefaults), options2) : writeDefaults;
}
function toBinary(schema, message, options2) {
  const writer = new BinaryWriter();
  compiledWriter(schema)(writer, makeWriteOptions(options2), message);
  return writer.finish();
}
function compiledWriter(desc) {
  let compiled = compiledWriters.get(desc);
  if (compiled === void 0) {
    compiled = compileMessage(desc);
  }
  return compiled;
}
function compileMessage(desc) {
  const typeName = desc.typeName;
  const sortedFields = desc.fields.concat().sort((a, b) => a.number - b.number);
  const foreignField = sortedFields[0];
  const fieldWriters = [];
  const compiled = (writer, opts, message) => {
    if (message.$typeName !== typeName && foreignField !== void 0) {
      throw new FieldError(foreignField, `cannot use ${foreignField} with message ${message.$typeName}`, "ForeignFieldError");
    }
    for (let i = 0; i < fieldWriters.length; i++) {
      fieldWriters[i](writer, opts, message);
    }
    const unknown = message.$unknown;
    if (unknown !== void 0 && opts.writeUnknownFields) {
      for (let i = 0; i < unknown.length; i++) {
        const { no, wireType, data } = unknown[i];
        writer.tag(no, wireType).raw(data);
      }
    }
  };
  compiledWriters.set(desc, compiled);
  for (const field3 of sortedFields) {
    fieldWriters.push(compileField(field3));
  }
  return compiled;
}
function compileField(field3) {
  switch (field3.fieldKind) {
    case "message":
    case "scalar":
    case "enum":
      return compileSingularField(field3);
    case "list":
      return compileListField(field3);
    case "map":
      return compileMapField(field3);
  }
}
function compileSingularField(field3) {
  const writeValue = compileSingularValue(field3);
  const localName = field3.localName;
  if (field3.oneof) {
    const oneofLocalName = field3.oneof.localName;
    return (writer, opts, message) => {
      const oneof = message[oneofLocalName];
      if (oneof.case === localName) {
        writeValue(writer, opts, oneof.value);
      }
    };
  }
  if (field3.presence != IMPLICIT4) {
    const requiredError = field3.presence == LEGACY_REQUIRED2 ? `cannot encode ${field3} to binary: required field not set` : void 0;
    return (writer, opts, message) => {
      const value = message[localName];
      if (value !== void 0 && Object.prototype.hasOwnProperty.call(message, localName)) {
        writeValue(writer, opts, value);
      } else if (requiredError !== void 0) {
        throw new Error(requiredError);
      }
    };
  }
  if (field3.fieldKind == "enum") {
    const zero = field3.enum.values[0].number;
    return (writer, opts, message) => {
      const value = message[localName];
      if (value !== zero) {
        writeValue(writer, opts, value);
      }
    };
  }
  switch (field3.scalar) {
    case ScalarType.BOOL:
      return (writer, opts, message) => {
        const value = message[localName];
        if (value !== false) {
          writeValue(writer, opts, value);
        }
      };
    case ScalarType.STRING:
      return (writer, opts, message) => {
        const value = message[localName];
        if (value !== "") {
          writeValue(writer, opts, value);
        }
      };
    case ScalarType.BYTES:
      return (writer, opts, message) => {
        const value = message[localName];
        if (!(value instanceof Uint8Array) || value.byteLength > 0) {
          writeValue(writer, opts, value);
        }
      };
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      return (writer, opts, message) => {
        const value = message[localName];
        if (!Object.is(value, 0)) {
          writeValue(writer, opts, value);
        }
      };
    default:
      return (writer, opts, message) => {
        const value = message[localName];
        if (value != 0) {
          writeValue(writer, opts, value);
        }
      };
  }
}
function compileSingularValue(field3) {
  switch (field3.fieldKind) {
    case "message": {
      const { toMessage } = localMessageMapper(field3);
      const writeChild = compileChildWriter(field3);
      return (writer, opts, value) => {
        writeChild(writer, opts, toMessage(value));
      };
    }
    case "scalar":
    case "enum": {
      const scalarType = field3.fieldKind == "enum" ? ScalarType.INT32 : field3.scalar;
      const fieldNo = field3.number;
      const wireType = writeTypeOfScalar(scalarType);
      const writeScalar = compileScalarValue(scalarType, field3.parent.typeName, field3.name);
      return (writer, opts, value) => {
        writer.tag(fieldNo, wireType);
        writeScalar(writer, value);
      };
    }
  }
}
function compileListField(field3) {
  const localName = field3.localName;
  const fieldNo = field3.number;
  switch (field3.listKind) {
    case "message": {
      const { toMessage } = localMessageMapper(field3);
      const writeChild = compileChildWriter(field3);
      return (writer, opts, message) => {
        const items = message[localName];
        for (let i = 0; i < items.length; i++) {
          writeChild(writer, opts, toMessage(items[i]));
        }
      };
    }
    case "scalar":
    case "enum": {
      const scalarType = field3.listKind == "enum" ? ScalarType.INT32 : field3.scalar;
      const writeScalar = compileScalarValue(scalarType, field3.parent.typeName, field3.name);
      if (field3.packed) {
        return (writer, opts, message) => {
          const items = message[localName];
          if (items.length == 0) {
            return;
          }
          writer.tag(fieldNo, WireType.LengthDelimited).fork();
          for (let i = 0; i < items.length; i++) {
            writeScalar(writer, items[i]);
          }
          writer.join();
        };
      }
      const wireType = writeTypeOfScalar(scalarType);
      return (writer, opts, message) => {
        const items = message[localName];
        for (let i = 0; i < items.length; i++) {
          writer.tag(fieldNo, wireType);
          writeScalar(writer, items[i]);
        }
      };
    }
  }
}
function compileMapField(field3) {
  const localName = field3.localName;
  const fieldNo = field3.number;
  const writeKey = compileMapKey(field3);
  if (field3.mapKind == "message") {
    const { toMessage } = localMessageMapper(field3);
    const writeMessage = compiledWriter(field3.message);
    return (writer, opts, message) => {
      const record = message[localName];
      const keys = Object.keys(record);
      for (let i = 0; i < keys.length; i++) {
        const key4 = keys[i];
        writer.tag(fieldNo, WireType.LengthDelimited).fork();
        writeKey(writer, key4);
        writer.tag(2, WireType.LengthDelimited).fork();
        writeMessage(writer, opts, toMessage(record[key4]));
        writer.join();
        writer.join();
      }
    };
  }
  const scalarType = field3.mapKind == "enum" ? ScalarType.INT32 : field3.scalar;
  const valueWireType = writeTypeOfScalar(scalarType);
  const writeScalar = compileScalarValue(scalarType, field3.parent.typeName, field3.name);
  return (writer, opts, message) => {
    const record = message[localName];
    const keys = Object.keys(record);
    for (let i = 0; i < keys.length; i++) {
      const key4 = keys[i];
      writer.tag(fieldNo, WireType.LengthDelimited).fork();
      writeKey(writer, key4);
      writer.tag(2, valueWireType);
      writeScalar(writer, record[key4]);
      writer.join();
    }
  };
}
function compileMapKey(field3) {
  const wireType = writeTypeOfScalar(field3.mapKey);
  const writeScalar = compileScalarValue(field3.mapKey, field3.parent.typeName, field3.name);
  const convertKey = compileMapKeyConverter(field3.mapKey);
  return (writer, key4) => {
    writer.tag(1, wireType);
    writeScalar(writer, convertKey(key4));
  };
}
function compileMapKeyConverter(type) {
  switch (type) {
    case ScalarType.STRING:
      return (key4) => key4;
    case ScalarType.BOOL:
      return (key4) => key4 === "true" ? true : key4 === "false" ? false : key4;
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
      return (key4) => {
        try {
          return protoInt64.uParse(key4);
        } catch (_a) {
          return key4;
        }
      };
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      return (key4) => {
        try {
          return protoInt64.parse(key4);
        } catch (_a) {
          return key4;
        }
      };
    default:
      return (key4) => {
        const n2 = Number.parseInt(key4);
        return Number.isFinite(n2) ? n2 : key4;
      };
  }
}
function compileScalarValue(type, messageName, fieldName) {
  const writeScalar = compileScalarWrite(type);
  return (writer, value) => {
    try {
      writeScalar(writer, value);
    } catch (e) {
      if (e instanceof Error) {
        throw new Error(`cannot encode field ${messageName}.${fieldName} to binary: ${e.message}`);
      }
      throw e;
    }
  };
}
function compileScalarWrite(type) {
  switch (type) {
    case ScalarType.STRING:
      return (writer, value) => writer.string(value);
    case ScalarType.BOOL:
      return (writer, value) => writer.bool(value);
    case ScalarType.DOUBLE:
      return (writer, value) => writer.double(value);
    case ScalarType.FLOAT:
      return (writer, value) => writer.float(value);
    case ScalarType.INT32:
      return (writer, value) => writer.int32(value);
    case ScalarType.INT64:
      return (writer, value) => writer.int64(value);
    case ScalarType.UINT64:
      return (writer, value) => writer.uint64(value);
    case ScalarType.FIXED64:
      return (writer, value) => writer.fixed64(value);
    case ScalarType.BYTES:
      return (writer, value) => writer.bytes(value);
    case ScalarType.FIXED32:
      return (writer, value) => writer.fixed32(value);
    case ScalarType.SFIXED32:
      return (writer, value) => writer.sfixed32(value);
    case ScalarType.SFIXED64:
      return (writer, value) => writer.sfixed64(value);
    case ScalarType.SINT64:
      return (writer, value) => writer.sint64(value);
    case ScalarType.UINT32:
      return (writer, value) => writer.uint32(value);
    case ScalarType.SINT32:
      return (writer, value) => writer.sint32(value);
  }
}
function writeField(writer, opts, msg, field3) {
  compileField(field3)(writer, opts, msg[unsafeLocal]);
}
function compileChildWriter(field3) {
  const fieldNo = field3.number;
  const writeMessage = compiledWriter(field3.message);
  if (field3.delimitedEncoding) {
    return (writer, opts, child) => {
      writer.tag(fieldNo, WireType.StartGroup);
      writeMessage(writer, opts, child);
      writer.tag(fieldNo, WireType.EndGroup);
    };
  }
  return (writer, opts, child) => {
    writer.tag(fieldNo, WireType.LengthDelimited).fork();
    writeMessage(writer, opts, child);
    writer.join();
  };
}
function writeTypeOfScalar(type) {
  switch (type) {
    case ScalarType.BYTES:
    case ScalarType.STRING:
      return WireType.LengthDelimited;
    case ScalarType.DOUBLE:
    case ScalarType.FIXED64:
    case ScalarType.SFIXED64:
      return WireType.Bit64;
    case ScalarType.FIXED32:
    case ScalarType.SFIXED32:
    case ScalarType.FLOAT:
      return WireType.Bit32;
    default:
      return WireType.Varint;
  }
}
var IMPLICIT4, LEGACY_REQUIRED2, writeDefaults, compiledWriters;
var init_to_binary = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/to-binary.js"() {
    init_binary_encoding();
    init_descriptors();
    init_error();
    init_unsafe();
    init_message();
    init_proto_int64();
    IMPLICIT4 = 2;
    LEGACY_REQUIRED2 = 3;
    writeDefaults = {
      writeUnknownFields: true
    };
    compiledWriters = /* @__PURE__ */ new WeakMap();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/reflect-check.js
function checkField(field3, value) {
  const check2 = field3.fieldKind == "list" ? isReflectList(value, field3) : field3.fieldKind == "map" ? isReflectMap(value, field3) : checkSingular(field3, value);
  if (check2 === true) {
    return void 0;
  }
  let reason;
  switch (field3.fieldKind) {
    case "list":
      reason = `expected ${formatReflectList(field3)}, got ${formatVal(value)}`;
      break;
    case "map":
      reason = `expected ${formatReflectMap(field3)}, got ${formatVal(value)}`;
      break;
    default: {
      reason = reasonSingular(field3, value, check2);
    }
  }
  return new FieldError(field3, reason);
}
function checkListItem(field3, index, value) {
  const check2 = checkSingular(field3, value);
  if (check2 !== true) {
    return new FieldError(field3, `list item #${index + 1}: ${reasonSingular(field3, value, check2)}`);
  }
  return void 0;
}
function checkMapEntry(field3, key4, value) {
  const checkKey = checkScalarValue(field3.mapKey)(key4);
  if (checkKey !== true) {
    return new FieldError(field3, `invalid map key: ${reasonSingular({ scalar: field3.mapKey }, key4, checkKey)}`);
  }
  const checkVal = checkSingular(field3, value);
  if (checkVal !== true) {
    return new FieldError(field3, `map entry ${formatVal(key4)}: ${reasonSingular(field3, value, checkVal)}`);
  }
  return void 0;
}
function checkSingular(field3, value) {
  if (field3.scalar !== void 0) {
    return checkScalarValue(field3.scalar)(value);
  }
  if (field3.enum !== void 0) {
    if (field3.enum.open) {
      return checkScalarValue(ScalarType.INT32)(value);
    }
    return field3.enum.values.some((v) => v.number === value);
  }
  return isReflectMessage(value, field3.message);
}
function checkScalarValue(scalar2) {
  switch (scalar2) {
    case ScalarType.DOUBLE:
      return (value) => typeof value == "number";
    case ScalarType.FLOAT:
      return (value) => {
        if (typeof value != "number") {
          return false;
        }
        if (!Number.isFinite(Math.fround(value)) && Number.isFinite(value)) {
          return `${value.toFixed()} out of range`;
        }
        return true;
      };
    case ScalarType.INT32:
    case ScalarType.SFIXED32:
    case ScalarType.SINT32:
      return (value) => {
        if (typeof value !== "number" || !Number.isInteger(value)) {
          return false;
        }
        if (value > INT32_MAX || value < INT32_MIN) {
          return `${value.toFixed()} out of range`;
        }
        return true;
      };
    case ScalarType.FIXED32:
    case ScalarType.UINT32:
      return (value) => {
        if (typeof value !== "number" || !Number.isInteger(value)) {
          return false;
        }
        if (value > UINT32_MAX || value < 0) {
          return `${value.toFixed()} out of range`;
        }
        return true;
      };
    case ScalarType.BOOL:
      return (value) => typeof value == "boolean";
    case ScalarType.STRING:
      return (value) => {
        if (typeof value != "string") {
          return false;
        }
        return getTextEncoding().checkUtf8(value) || "invalid UTF8";
      };
    case ScalarType.BYTES:
      return (value) => value instanceof Uint8Array;
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      return (value) => {
        if (typeof value == "bigint" || typeof value == "number" || typeof value == "string" && value.length > 0) {
          try {
            protoInt64.parse(value);
            return true;
          } catch (_) {
            return `${value} out of range`;
          }
        }
        return false;
      };
    case ScalarType.FIXED64:
    case ScalarType.UINT64:
      return (value) => {
        if (typeof value == "bigint" || typeof value == "number" || typeof value == "string" && value.length > 0) {
          try {
            protoInt64.uParse(value);
            return true;
          } catch (_) {
            return `${value} out of range`;
          }
        }
        return false;
      };
  }
}
function reasonSingular(field3, val, details) {
  details = typeof details == "string" ? `: ${details}` : `, got ${formatVal(val)}`;
  if (field3.scalar !== void 0) {
    return `expected ${scalarTypeDescription(field3.scalar)}` + details;
  }
  if (field3.enum !== void 0) {
    return `expected ${field3.enum.toString()}` + details;
  }
  return `expected ${formatReflectMessage(field3.message)}` + details;
}
function formatVal(val) {
  switch (typeof val) {
    case "object":
      if (val === null) {
        return "null";
      }
      if (val instanceof Uint8Array) {
        return `Uint8Array(${val.length})`;
      }
      if (Array.isArray(val)) {
        return `Array(${val.length})`;
      }
      if (isReflectList(val)) {
        return formatReflectList(val.field());
      }
      if (isReflectMap(val)) {
        return formatReflectMap(val.field());
      }
      if (isReflectMessage(val)) {
        return formatReflectMessage(val.desc);
      }
      if (isMessage(val)) {
        return `message ${val.$typeName}`;
      }
      return "object";
    case "string":
      return val.length > 30 ? "string" : `"${val.split('"').join('\\"')}"`;
    case "boolean":
      return String(val);
    case "number":
      return String(val);
    case "bigint":
      return String(val) + "n";
    default:
      return typeof val;
  }
}
function formatReflectMessage(desc) {
  return `ReflectMessage (${desc.typeName})`;
}
function formatReflectList(field3) {
  switch (field3.listKind) {
    case "message":
      return `ReflectList (${field3.message.toString()})`;
    case "enum":
      return `ReflectList (${field3.enum.toString()})`;
    case "scalar":
      return `ReflectList (${ScalarType[field3.scalar]})`;
  }
}
function formatReflectMap(field3) {
  switch (field3.mapKind) {
    case "message":
      return `ReflectMap (${ScalarType[field3.mapKey]}, ${field3.message.toString()})`;
    case "enum":
      return `ReflectMap (${ScalarType[field3.mapKey]}, ${field3.enum.toString()})`;
    case "scalar":
      return `ReflectMap (${ScalarType[field3.mapKey]}, ${ScalarType[field3.scalar]})`;
  }
}
function scalarTypeDescription(scalar2) {
  switch (scalar2) {
    case ScalarType.STRING:
      return "string";
    case ScalarType.BOOL:
      return "boolean";
    case ScalarType.INT64:
    case ScalarType.SINT64:
    case ScalarType.SFIXED64:
      return "bigint (int64)";
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
      return "bigint (uint64)";
    case ScalarType.BYTES:
      return "Uint8Array";
    case ScalarType.DOUBLE:
      return "number (float64)";
    case ScalarType.FLOAT:
      return "number (float32)";
    case ScalarType.FIXED32:
    case ScalarType.UINT32:
      return "number (uint32)";
    case ScalarType.INT32:
    case ScalarType.SFIXED32:
    case ScalarType.SINT32:
      return "number (int32)";
  }
}
var init_reflect_check = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/reflect-check.js"() {
    init_descriptors();
    init_is_message();
    init_error();
    init_guard();
    init_binary_encoding();
    init_text_encoding();
    init_proto_int64();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/reflect.js
function reflect(messageDesc2, message, check2 = true) {
  return new ReflectMessageImpl(messageDesc2, message, check2);
}
function assertOwn(owner, member) {
  if (member.parent.typeName !== owner.$typeName) {
    throw new FieldError(member, `cannot use ${member.toString()} with message ${owner.$typeName}`, "ForeignFieldError");
  }
}
function messageToLocal(field3, value) {
  if (!isReflectMessage(value)) {
    return value;
  }
  if (isWrapper(value.message) && !field3.oneof && field3.fieldKind == "message") {
    return value.message.value;
  }
  if (value.desc.typeName == "google.protobuf.Struct" && field3.parent.typeName != "google.protobuf.Value") {
    return wktStructToLocal(value.message);
  }
  return value.message;
}
function messageToReflect(field3, value, check2) {
  if (value !== void 0) {
    if (isWrapperDesc(field3.message) && !field3.oneof && field3.fieldKind == "message") {
      value = {
        $typeName: field3.message.typeName,
        value: longToReflect(field3.message.fields[0], value)
      };
    } else if (field3.message.typeName == "google.protobuf.Struct" && field3.parent.typeName != "google.protobuf.Value" && isObject(value)) {
      value = wktStructToReflect(value);
    }
  }
  return new ReflectMessageImpl(field3.message, value, check2);
}
function listItemToLocal(field3, value) {
  if (field3.listKind == "message") {
    return messageToLocal(field3, value);
  }
  return longToLocal(field3, value);
}
function listItemToReflect(field3, value, check2) {
  if (field3.listKind == "message") {
    return messageToReflect(field3, value, check2);
  }
  return longToReflect(field3, value);
}
function mapValueToLocal(field3, value) {
  if (field3.mapKind == "message") {
    return messageToLocal(field3, value);
  }
  return longToLocal(field3, value);
}
function mapValueToReflect(field3, value, check2) {
  if (field3.mapKind == "message") {
    return messageToReflect(field3, value, check2);
  }
  return value;
}
function mapKeyToLocal(key4) {
  return typeof key4 == "string" || typeof key4 == "number" ? key4 : String(key4);
}
function mapKeyToReflect(key4, type) {
  switch (type) {
    case ScalarType.STRING:
      return key4;
    case ScalarType.INT32:
    case ScalarType.FIXED32:
    case ScalarType.UINT32:
    case ScalarType.SFIXED32:
    case ScalarType.SINT32: {
      const n2 = Number.parseInt(key4);
      if (Number.isFinite(n2)) {
        return n2;
      }
      break;
    }
    case ScalarType.BOOL:
      switch (key4) {
        case "true":
          return true;
        case "false":
          return false;
      }
      break;
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
      try {
        return protoInt64.uParse(key4);
      } catch (_a) {
      }
      break;
    default:
      try {
        return protoInt64.parse(key4);
      } catch (_b) {
      }
      break;
  }
  return key4;
}
function longToReflect(field3, value) {
  switch (field3.scalar) {
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      if ("longAsString" in field3 && field3.longAsString && typeof value == "string") {
        value = protoInt64.parse(value);
      }
      break;
    case ScalarType.FIXED64:
    case ScalarType.UINT64:
      if ("longAsString" in field3 && field3.longAsString && typeof value == "string") {
        value = protoInt64.uParse(value);
      }
      break;
  }
  return value;
}
function longToLocal(field3, value) {
  switch (field3.scalar) {
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      if ("longAsString" in field3 && field3.longAsString) {
        value = String(value);
      } else if (typeof value == "string" || typeof value == "number") {
        value = protoInt64.parse(value);
      }
      break;
    case ScalarType.FIXED64:
    case ScalarType.UINT64:
      if ("longAsString" in field3 && field3.longAsString) {
        value = String(value);
      } else if (typeof value == "string" || typeof value == "number") {
        value = protoInt64.uParse(value);
      }
      break;
  }
  return value;
}
var messageSortedFields, ReflectMessageImpl, ReflectListImpl, ReflectMapImpl;
var init_reflect = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/reflect/reflect.js"() {
    init_descriptors();
    init_reflect_check();
    init_error();
    init_unsafe();
    init_create();
    init_wrappers();
    init_scalar();
    init_proto_int64();
    init_guard();
    init_message();
    messageSortedFields = /* @__PURE__ */ new WeakMap();
    ReflectMessageImpl = class {
      get sortedFields() {
        const cached = messageSortedFields.get(this.desc);
        if (cached) {
          return cached;
        }
        const sortedFields = this.desc.fields.concat().sort((a, b) => a.number - b.number);
        messageSortedFields.set(this.desc, sortedFields);
        return sortedFields;
      }
      constructor(messageDesc2, message, check2 = true) {
        this.lists = /* @__PURE__ */ new Map();
        this.maps = /* @__PURE__ */ new Map();
        this.check = check2;
        this.desc = messageDesc2;
        this.message = this[unsafeLocal] = message !== null && message !== void 0 ? message : create(messageDesc2);
        this.fields = messageDesc2.fields;
        this.oneofs = messageDesc2.oneofs;
        this.members = messageDesc2.members;
      }
      findNumber(number) {
        if (!this._fieldsByNumber) {
          this._fieldsByNumber = new Map(this.desc.fields.map((f) => [f.number, f]));
        }
        return this._fieldsByNumber.get(number);
      }
      oneofCase(oneof) {
        assertOwn(this.message, oneof);
        return unsafeOneofCase(this.message, oneof);
      }
      isSet(field3) {
        assertOwn(this.message, field3);
        return unsafeIsSet(this.message, field3);
      }
      clear(field3) {
        assertOwn(this.message, field3);
        unsafeClear(this.message, field3);
      }
      get(field3) {
        assertOwn(this.message, field3);
        const value = unsafeGet(this.message, field3);
        switch (field3.fieldKind) {
          case "list":
            let list6 = this.lists.get(field3);
            if (!list6 || list6[unsafeLocal] !== value) {
              this.lists.set(
                field3,
                // biome-ignore lint/suspicious/noAssignInExpressions: no
                list6 = new ReflectListImpl(field3, value, this.check)
              );
            }
            return list6;
          case "map":
            let map2 = this.maps.get(field3);
            if (!map2 || map2[unsafeLocal] !== value) {
              this.maps.set(
                field3,
                // biome-ignore lint/suspicious/noAssignInExpressions: no
                map2 = new ReflectMapImpl(field3, value, this.check)
              );
            }
            return map2;
          case "message":
            return messageToReflect(field3, value, this.check);
          case "scalar":
            return value === void 0 ? scalarZeroValue(field3.scalar, false) : longToReflect(field3, value);
          case "enum":
            return value !== null && value !== void 0 ? value : field3.enum.values[0].number;
        }
      }
      set(field3, value) {
        assertOwn(this.message, field3);
        if (this.check) {
          const err = checkField(field3, value);
          if (err) {
            throw err;
          }
        }
        let local;
        if (field3.fieldKind == "message") {
          local = messageToLocal(field3, value);
        } else if (isReflectMap(value) || isReflectList(value)) {
          local = value[unsafeLocal];
        } else {
          local = longToLocal(field3, value);
        }
        unsafeSet(this.message, field3, local);
      }
      getUnknown() {
        return this.message.$unknown;
      }
      setUnknown(value) {
        this.message.$unknown = value;
      }
    };
    ReflectListImpl = class {
      field() {
        return this._field;
      }
      get size() {
        return this._arr.length;
      }
      constructor(field3, unsafeInput, check2) {
        this._field = field3;
        this._arr = this[unsafeLocal] = unsafeInput;
        this.check = check2;
      }
      get(index) {
        const item = this._arr[index];
        return item === void 0 ? void 0 : listItemToReflect(this._field, item, this.check);
      }
      set(index, item) {
        if (index < 0 || index >= this._arr.length) {
          throw new FieldError(this._field, `list item #${index + 1}: out of range`);
        }
        if (this.check) {
          const err = checkListItem(this._field, index, item);
          if (err) {
            throw err;
          }
        }
        this._arr[index] = listItemToLocal(this._field, item);
      }
      add(item) {
        if (this.check) {
          const err = checkListItem(this._field, this._arr.length, item);
          if (err) {
            throw err;
          }
        }
        this._arr.push(listItemToLocal(this._field, item));
        return void 0;
      }
      clear() {
        this._arr.splice(0, this._arr.length);
      }
      [Symbol.iterator]() {
        return this.values();
      }
      keys() {
        return this._arr.keys();
      }
      *values() {
        for (const item of this._arr) {
          yield listItemToReflect(this._field, item, this.check);
        }
      }
      *entries() {
        for (let i = 0; i < this._arr.length; i++) {
          yield [i, listItemToReflect(this._field, this._arr[i], this.check)];
        }
      }
    };
    ReflectMapImpl = class {
      constructor(field3, unsafeInput, check2 = true) {
        this.obj = this[unsafeLocal] = unsafeInput !== null && unsafeInput !== void 0 ? unsafeInput : {};
        this.check = check2;
        this._field = field3;
      }
      field() {
        return this._field;
      }
      set(key4, value) {
        if (this.check) {
          const err = checkMapEntry(this._field, key4, value);
          if (err) {
            throw err;
          }
        }
        setOwn(this.obj, mapKeyToLocal(key4), mapValueToLocal(this._field, value));
        return this;
      }
      delete(key4) {
        const k = mapKeyToLocal(key4);
        const has2 = Object.prototype.hasOwnProperty.call(this.obj, k);
        if (has2) {
          delete this.obj[k];
        }
        return has2;
      }
      clear() {
        for (const key4 of Object.keys(this.obj)) {
          delete this.obj[key4];
        }
      }
      get(key4) {
        let val = getOwn(this.obj, mapKeyToLocal(key4));
        if (val !== void 0) {
          val = mapValueToReflect(this._field, val, this.check);
        }
        return val;
      }
      has(key4) {
        return Object.prototype.hasOwnProperty.call(this.obj, mapKeyToLocal(key4));
      }
      *keys() {
        for (const objKey of Object.keys(this.obj)) {
          yield mapKeyToReflect(objKey, this._field.mapKey);
        }
      }
      *entries() {
        for (const objEntry of Object.entries(this.obj)) {
          yield [
            mapKeyToReflect(objEntry[0], this._field.mapKey),
            mapValueToReflect(this._field, objEntry[1], this.check)
          ];
        }
      }
      [Symbol.iterator]() {
        return this.entries();
      }
      get size() {
        return Object.keys(this.obj).length;
      }
      *values() {
        for (const val of Object.values(this.obj)) {
          yield mapValueToReflect(this._field, val, this.check);
        }
      }
      forEach(callbackfn, thisArg) {
        for (const mapEntry of this.entries()) {
          callbackfn.call(thisArg, mapEntry[1], mapEntry[0], this);
        }
      }
    };
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/clone.js
var init_clone = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/clone.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/message.js
function messageDesc(file, path3, ...paths) {
  return paths.reduce((acc, cur) => acc.nestedMessages[cur], file.messages[path3]);
}
var init_message2 = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/message.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/enum.js
var init_enum = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/enum.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/descriptor_pb.js
var file_google_protobuf_descriptor, FileDescriptorProtoSchema, ExtensionRangeOptions_VerificationState, FieldDescriptorProto_Type, FieldDescriptorProto_Label, FileOptions_OptimizeMode, FieldOptions_CType, FieldOptions_JSType, FieldOptions_OptionRetention, FieldOptions_OptionTargetType, MethodOptions_IdempotencyLevel, FeatureSet_VisibilityFeature_DefaultSymbolVisibility, FeatureSet_ProtoLimitsFeature_EnforceProtoLimits, FeatureSet_FieldPresence, FeatureSet_EnumType, FeatureSet_RepeatedFieldEncoding, FeatureSet_Utf8Validation, FeatureSet_MessageEncoding, FeatureSet_JsonFormat, FeatureSet_EnforceNamingStyle, GeneratedCodeInfo_Annotation_Semantic, Edition, SymbolVisibility;
var init_descriptor_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/descriptor_pb.js"() {
    init_boot();
    init_message2();
    file_google_protobuf_descriptor = /* @__PURE__ */ boot({ "name": "google/protobuf/descriptor.proto", "package": "google.protobuf", "messageType": [{ "name": "FileDescriptorSet", "field": [{ "name": "file", "number": 1, "type": 11, "label": 3, "typeName": ".google.protobuf.FileDescriptorProto" }], "extensionRange": [{ "start": 536e6, "end": 536000001 }] }, { "name": "FileDescriptorProto", "field": [{ "name": "name", "number": 1, "type": 9, "label": 1 }, { "name": "package", "number": 2, "type": 9, "label": 1 }, { "name": "dependency", "number": 3, "type": 9, "label": 3 }, { "name": "public_dependency", "number": 10, "type": 5, "label": 3 }, { "name": "weak_dependency", "number": 11, "type": 5, "label": 3 }, { "name": "option_dependency", "number": 15, "type": 9, "label": 3 }, { "name": "message_type", "number": 4, "type": 11, "label": 3, "typeName": ".google.protobuf.DescriptorProto" }, { "name": "enum_type", "number": 5, "type": 11, "label": 3, "typeName": ".google.protobuf.EnumDescriptorProto" }, { "name": "service", "number": 6, "type": 11, "label": 3, "typeName": ".google.protobuf.ServiceDescriptorProto" }, { "name": "extension", "number": 7, "type": 11, "label": 3, "typeName": ".google.protobuf.FieldDescriptorProto" }, { "name": "options", "number": 8, "type": 11, "label": 1, "typeName": ".google.protobuf.FileOptions" }, { "name": "source_code_info", "number": 9, "type": 11, "label": 1, "typeName": ".google.protobuf.SourceCodeInfo" }, { "name": "syntax", "number": 12, "type": 9, "label": 1 }, { "name": "edition", "number": 14, "type": 14, "label": 1, "typeName": ".google.protobuf.Edition" }] }, { "name": "DescriptorProto", "field": [{ "name": "name", "number": 1, "type": 9, "label": 1 }, { "name": "field", "number": 2, "type": 11, "label": 3, "typeName": ".google.protobuf.FieldDescriptorProto" }, { "name": "extension", "number": 6, "type": 11, "label": 3, "typeName": ".google.protobuf.FieldDescriptorProto" }, { "name": "nested_type", "number": 3, "type": 11, "label": 3, "typeName": ".google.protobuf.DescriptorProto" }, { "name": "enum_type", "number": 4, "type": 11, "label": 3, "typeName": ".google.protobuf.EnumDescriptorProto" }, { "name": "extension_range", "number": 5, "type": 11, "label": 3, "typeName": ".google.protobuf.DescriptorProto.ExtensionRange" }, { "name": "oneof_decl", "number": 8, "type": 11, "label": 3, "typeName": ".google.protobuf.OneofDescriptorProto" }, { "name": "options", "number": 7, "type": 11, "label": 1, "typeName": ".google.protobuf.MessageOptions" }, { "name": "reserved_range", "number": 9, "type": 11, "label": 3, "typeName": ".google.protobuf.DescriptorProto.ReservedRange" }, { "name": "reserved_name", "number": 10, "type": 9, "label": 3 }, { "name": "visibility", "number": 11, "type": 14, "label": 1, "typeName": ".google.protobuf.SymbolVisibility" }], "nestedType": [{ "name": "ExtensionRange", "field": [{ "name": "start", "number": 1, "type": 5, "label": 1 }, { "name": "end", "number": 2, "type": 5, "label": 1 }, { "name": "options", "number": 3, "type": 11, "label": 1, "typeName": ".google.protobuf.ExtensionRangeOptions" }] }, { "name": "ReservedRange", "field": [{ "name": "start", "number": 1, "type": 5, "label": 1 }, { "name": "end", "number": 2, "type": 5, "label": 1 }] }] }, { "name": "ExtensionRangeOptions", "field": [{ "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }, { "name": "declaration", "number": 2, "type": 11, "label": 3, "typeName": ".google.protobuf.ExtensionRangeOptions.Declaration", "options": { "retention": 2 } }, { "name": "features", "number": 50, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "verification", "number": 3, "type": 14, "label": 1, "typeName": ".google.protobuf.ExtensionRangeOptions.VerificationState", "defaultValue": "UNVERIFIED", "options": { "retention": 2 } }], "nestedType": [{ "name": "Declaration", "field": [{ "name": "number", "number": 1, "type": 5, "label": 1 }, { "name": "full_name", "number": 2, "type": 9, "label": 1 }, { "name": "type", "number": 3, "type": 9, "label": 1 }, { "name": "reserved", "number": 5, "type": 8, "label": 1 }, { "name": "repeated", "number": 6, "type": 8, "label": 1 }] }], "enumType": [{ "name": "VerificationState", "value": [{ "name": "DECLARATION", "number": 0 }, { "name": "UNVERIFIED", "number": 1 }] }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "FieldDescriptorProto", "field": [{ "name": "name", "number": 1, "type": 9, "label": 1 }, { "name": "number", "number": 3, "type": 5, "label": 1 }, { "name": "label", "number": 4, "type": 14, "label": 1, "typeName": ".google.protobuf.FieldDescriptorProto.Label" }, { "name": "type", "number": 5, "type": 14, "label": 1, "typeName": ".google.protobuf.FieldDescriptorProto.Type" }, { "name": "type_name", "number": 6, "type": 9, "label": 1 }, { "name": "extendee", "number": 2, "type": 9, "label": 1 }, { "name": "default_value", "number": 7, "type": 9, "label": 1 }, { "name": "oneof_index", "number": 9, "type": 5, "label": 1 }, { "name": "json_name", "number": 10, "type": 9, "label": 1 }, { "name": "options", "number": 8, "type": 11, "label": 1, "typeName": ".google.protobuf.FieldOptions" }, { "name": "proto3_optional", "number": 17, "type": 8, "label": 1 }], "enumType": [{ "name": "Type", "value": [{ "name": "TYPE_DOUBLE", "number": 1 }, { "name": "TYPE_FLOAT", "number": 2 }, { "name": "TYPE_INT64", "number": 3 }, { "name": "TYPE_UINT64", "number": 4 }, { "name": "TYPE_INT32", "number": 5 }, { "name": "TYPE_FIXED64", "number": 6 }, { "name": "TYPE_FIXED32", "number": 7 }, { "name": "TYPE_BOOL", "number": 8 }, { "name": "TYPE_STRING", "number": 9 }, { "name": "TYPE_GROUP", "number": 10 }, { "name": "TYPE_MESSAGE", "number": 11 }, { "name": "TYPE_BYTES", "number": 12 }, { "name": "TYPE_UINT32", "number": 13 }, { "name": "TYPE_ENUM", "number": 14 }, { "name": "TYPE_SFIXED32", "number": 15 }, { "name": "TYPE_SFIXED64", "number": 16 }, { "name": "TYPE_SINT32", "number": 17 }, { "name": "TYPE_SINT64", "number": 18 }] }, { "name": "Label", "value": [{ "name": "LABEL_OPTIONAL", "number": 1 }, { "name": "LABEL_REPEATED", "number": 3 }, { "name": "LABEL_REQUIRED", "number": 2 }] }] }, { "name": "OneofDescriptorProto", "field": [{ "name": "name", "number": 1, "type": 9, "label": 1 }, { "name": "options", "number": 2, "type": 11, "label": 1, "typeName": ".google.protobuf.OneofOptions" }] }, { "name": "EnumDescriptorProto", "field": [{ "name": "name", "number": 1, "type": 9, "label": 1 }, { "name": "value", "number": 2, "type": 11, "label": 3, "typeName": ".google.protobuf.EnumValueDescriptorProto" }, { "name": "options", "number": 3, "type": 11, "label": 1, "typeName": ".google.protobuf.EnumOptions" }, { "name": "reserved_range", "number": 4, "type": 11, "label": 3, "typeName": ".google.protobuf.EnumDescriptorProto.EnumReservedRange" }, { "name": "reserved_name", "number": 5, "type": 9, "label": 3 }, { "name": "visibility", "number": 6, "type": 14, "label": 1, "typeName": ".google.protobuf.SymbolVisibility" }], "nestedType": [{ "name": "EnumReservedRange", "field": [{ "name": "start", "number": 1, "type": 5, "label": 1 }, { "name": "end", "number": 2, "type": 5, "label": 1 }] }] }, { "name": "EnumValueDescriptorProto", "field": [{ "name": "name", "number": 1, "type": 9, "label": 1 }, { "name": "number", "number": 2, "type": 5, "label": 1 }, { "name": "options", "number": 3, "type": 11, "label": 1, "typeName": ".google.protobuf.EnumValueOptions" }] }, { "name": "ServiceDescriptorProto", "field": [{ "name": "name", "number": 1, "type": 9, "label": 1 }, { "name": "method", "number": 2, "type": 11, "label": 3, "typeName": ".google.protobuf.MethodDescriptorProto" }, { "name": "options", "number": 3, "type": 11, "label": 1, "typeName": ".google.protobuf.ServiceOptions" }] }, { "name": "MethodDescriptorProto", "field": [{ "name": "name", "number": 1, "type": 9, "label": 1 }, { "name": "input_type", "number": 2, "type": 9, "label": 1 }, { "name": "output_type", "number": 3, "type": 9, "label": 1 }, { "name": "options", "number": 4, "type": 11, "label": 1, "typeName": ".google.protobuf.MethodOptions" }, { "name": "client_streaming", "number": 5, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "server_streaming", "number": 6, "type": 8, "label": 1, "defaultValue": "false" }] }, { "name": "FileOptions", "field": [{ "name": "java_package", "number": 1, "type": 9, "label": 1 }, { "name": "java_outer_classname", "number": 8, "type": 9, "label": 1 }, { "name": "java_multiple_files", "number": 10, "type": 8, "label": 1, "defaultValue": "false", "options": {} }, { "name": "java_generate_equals_and_hash", "number": 20, "type": 8, "label": 1, "options": { "deprecated": true } }, { "name": "java_string_check_utf8", "number": 27, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "optimize_for", "number": 9, "type": 14, "label": 1, "typeName": ".google.protobuf.FileOptions.OptimizeMode", "defaultValue": "SPEED" }, { "name": "go_package", "number": 11, "type": 9, "label": 1 }, { "name": "cc_generic_services", "number": 16, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "java_generic_services", "number": 17, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "py_generic_services", "number": 18, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "deprecated", "number": 23, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "cc_enable_arenas", "number": 31, "type": 8, "label": 1, "defaultValue": "true", "options": {} }, { "name": "objc_class_prefix", "number": 36, "type": 9, "label": 1 }, { "name": "csharp_namespace", "number": 37, "type": 9, "label": 1 }, { "name": "swift_prefix", "number": 39, "type": 9, "label": 1 }, { "name": "php_class_prefix", "number": 40, "type": 9, "label": 1 }, { "name": "php_namespace", "number": 41, "type": 9, "label": 1 }, { "name": "php_metadata_namespace", "number": 44, "type": 9, "label": 1 }, { "name": "ruby_package", "number": 45, "type": 9, "label": 1 }, { "name": "features", "number": 50, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }], "enumType": [{ "name": "OptimizeMode", "value": [{ "name": "SPEED", "number": 1 }, { "name": "CODE_SIZE", "number": 2 }, { "name": "LITE_RUNTIME", "number": 3 }] }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "MessageOptions", "field": [{ "name": "message_set_wire_format", "number": 1, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "no_standard_descriptor_accessor", "number": 2, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "deprecated", "number": 3, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "map_entry", "number": 7, "type": 8, "label": 1 }, { "name": "deprecated_legacy_json_field_conflicts", "number": 11, "type": 8, "label": 1, "options": { "deprecated": true } }, { "name": "features", "number": 12, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "FieldOptions", "field": [{ "name": "ctype", "number": 1, "type": 14, "label": 1, "typeName": ".google.protobuf.FieldOptions.CType", "defaultValue": "STRING" }, { "name": "packed", "number": 2, "type": 8, "label": 1 }, { "name": "jstype", "number": 6, "type": 14, "label": 1, "typeName": ".google.protobuf.FieldOptions.JSType", "defaultValue": "JS_NORMAL" }, { "name": "lazy", "number": 5, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "unverified_lazy", "number": 15, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "deprecated", "number": 3, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "weak", "number": 10, "type": 8, "label": 1, "defaultValue": "false", "options": { "deprecated": true } }, { "name": "debug_redact", "number": 16, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "retention", "number": 17, "type": 14, "label": 1, "typeName": ".google.protobuf.FieldOptions.OptionRetention" }, { "name": "targets", "number": 19, "type": 14, "label": 3, "typeName": ".google.protobuf.FieldOptions.OptionTargetType" }, { "name": "edition_defaults", "number": 20, "type": 11, "label": 3, "typeName": ".google.protobuf.FieldOptions.EditionDefault" }, { "name": "features", "number": 21, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "feature_support", "number": 22, "type": 11, "label": 1, "typeName": ".google.protobuf.FieldOptions.FeatureSupport" }, { "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }], "nestedType": [{ "name": "EditionDefault", "field": [{ "name": "edition", "number": 3, "type": 14, "label": 1, "typeName": ".google.protobuf.Edition" }, { "name": "value", "number": 2, "type": 9, "label": 1 }] }, { "name": "FeatureSupport", "field": [{ "name": "edition_introduced", "number": 1, "type": 14, "label": 1, "typeName": ".google.protobuf.Edition" }, { "name": "edition_deprecated", "number": 2, "type": 14, "label": 1, "typeName": ".google.protobuf.Edition" }, { "name": "deprecation_warning", "number": 3, "type": 9, "label": 1 }, { "name": "edition_removed", "number": 4, "type": 14, "label": 1, "typeName": ".google.protobuf.Edition" }, { "name": "removal_error", "number": 5, "type": 9, "label": 1 }] }], "enumType": [{ "name": "CType", "value": [{ "name": "STRING", "number": 0 }, { "name": "CORD", "number": 1 }, { "name": "STRING_PIECE", "number": 2 }] }, { "name": "JSType", "value": [{ "name": "JS_NORMAL", "number": 0 }, { "name": "JS_STRING", "number": 1 }, { "name": "JS_NUMBER", "number": 2 }] }, { "name": "OptionRetention", "value": [{ "name": "RETENTION_UNKNOWN", "number": 0 }, { "name": "RETENTION_RUNTIME", "number": 1 }, { "name": "RETENTION_SOURCE", "number": 2 }] }, { "name": "OptionTargetType", "value": [{ "name": "TARGET_TYPE_UNKNOWN", "number": 0 }, { "name": "TARGET_TYPE_FILE", "number": 1 }, { "name": "TARGET_TYPE_EXTENSION_RANGE", "number": 2 }, { "name": "TARGET_TYPE_MESSAGE", "number": 3 }, { "name": "TARGET_TYPE_FIELD", "number": 4 }, { "name": "TARGET_TYPE_ONEOF", "number": 5 }, { "name": "TARGET_TYPE_ENUM", "number": 6 }, { "name": "TARGET_TYPE_ENUM_ENTRY", "number": 7 }, { "name": "TARGET_TYPE_SERVICE", "number": 8 }, { "name": "TARGET_TYPE_METHOD", "number": 9 }] }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "OneofOptions", "field": [{ "name": "features", "number": 1, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "EnumOptions", "field": [{ "name": "allow_alias", "number": 2, "type": 8, "label": 1 }, { "name": "deprecated", "number": 3, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "deprecated_legacy_json_field_conflicts", "number": 6, "type": 8, "label": 1, "options": { "deprecated": true } }, { "name": "features", "number": 7, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "EnumValueOptions", "field": [{ "name": "deprecated", "number": 1, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "features", "number": 2, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "debug_redact", "number": 3, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "feature_support", "number": 4, "type": 11, "label": 1, "typeName": ".google.protobuf.FieldOptions.FeatureSupport" }, { "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "ServiceOptions", "field": [{ "name": "features", "number": 34, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "deprecated", "number": 33, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "MethodOptions", "field": [{ "name": "deprecated", "number": 33, "type": 8, "label": 1, "defaultValue": "false" }, { "name": "idempotency_level", "number": 34, "type": 14, "label": 1, "typeName": ".google.protobuf.MethodOptions.IdempotencyLevel", "defaultValue": "IDEMPOTENCY_UNKNOWN" }, { "name": "features", "number": 35, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "uninterpreted_option", "number": 999, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption" }], "enumType": [{ "name": "IdempotencyLevel", "value": [{ "name": "IDEMPOTENCY_UNKNOWN", "number": 0 }, { "name": "NO_SIDE_EFFECTS", "number": 1 }, { "name": "IDEMPOTENT", "number": 2 }] }], "extensionRange": [{ "start": 990, "end": 999 }, { "start": 1e3, "end": 536870912 }] }, { "name": "UninterpretedOption", "field": [{ "name": "name", "number": 2, "type": 11, "label": 3, "typeName": ".google.protobuf.UninterpretedOption.NamePart" }, { "name": "identifier_value", "number": 3, "type": 9, "label": 1 }, { "name": "positive_int_value", "number": 4, "type": 4, "label": 1 }, { "name": "negative_int_value", "number": 5, "type": 3, "label": 1 }, { "name": "double_value", "number": 6, "type": 1, "label": 1 }, { "name": "string_value", "number": 7, "type": 12, "label": 1 }, { "name": "aggregate_value", "number": 8, "type": 9, "label": 1 }], "nestedType": [{ "name": "NamePart", "field": [{ "name": "name_part", "number": 1, "type": 9, "label": 2 }, { "name": "is_extension", "number": 2, "type": 8, "label": 2 }] }] }, { "name": "FeatureSet", "field": [{ "name": "field_presence", "number": 1, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.FieldPresence", "options": { "retention": 1, "targets": [4, 1], "editionDefaults": [{ "value": "EXPLICIT", "edition": 900 }, { "value": "IMPLICIT", "edition": 999 }, { "value": "EXPLICIT", "edition": 1e3 }] } }, { "name": "enum_type", "number": 2, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.EnumType", "options": { "retention": 1, "targets": [6, 1], "editionDefaults": [{ "value": "CLOSED", "edition": 900 }, { "value": "OPEN", "edition": 999 }] } }, { "name": "repeated_field_encoding", "number": 3, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.RepeatedFieldEncoding", "options": { "retention": 1, "targets": [4, 1], "editionDefaults": [{ "value": "EXPANDED", "edition": 900 }, { "value": "PACKED", "edition": 999 }] } }, { "name": "utf8_validation", "number": 4, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.Utf8Validation", "options": { "retention": 1, "targets": [4, 1], "editionDefaults": [{ "value": "NONE", "edition": 900 }, { "value": "VERIFY", "edition": 999 }] } }, { "name": "message_encoding", "number": 5, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.MessageEncoding", "options": { "retention": 1, "targets": [4, 1], "editionDefaults": [{ "value": "LENGTH_PREFIXED", "edition": 900 }] } }, { "name": "json_format", "number": 6, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.JsonFormat", "options": { "retention": 1, "targets": [3, 6, 1], "editionDefaults": [{ "value": "LEGACY_BEST_EFFORT", "edition": 900 }, { "value": "ALLOW", "edition": 999 }] } }, { "name": "enforce_naming_style", "number": 7, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.EnforceNamingStyle", "options": { "retention": 2, "targets": [1, 2, 3, 4, 5, 6, 7, 8, 9], "editionDefaults": [{ "value": "STYLE_LEGACY", "edition": 900 }, { "value": "STYLE2024", "edition": 1001 }, { "value": "STYLE2026", "edition": 1002 }] } }, { "name": "default_symbol_visibility", "number": 8, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.VisibilityFeature.DefaultSymbolVisibility", "options": { "retention": 2, "targets": [1], "editionDefaults": [{ "value": "EXPORT_ALL", "edition": 900 }, { "value": "EXPORT_TOP_LEVEL", "edition": 1001 }, { "value": "STRICT", "edition": 1002 }] } }, { "name": "enforce_proto_limits", "number": 9, "type": 14, "label": 1, "typeName": ".google.protobuf.FeatureSet.ProtoLimitsFeature.EnforceProtoLimits", "options": { "retention": 2, "targets": [6, 3, 4, 5], "editionDefaults": [{ "value": "LEGACY_NO_EXPLICIT_LIMITS", "edition": 900 }, { "value": "PROTO_LIMITS2026", "edition": 1002 }] } }], "nestedType": [{ "name": "VisibilityFeature", "enumType": [{ "name": "DefaultSymbolVisibility", "value": [{ "name": "DEFAULT_SYMBOL_VISIBILITY_UNKNOWN", "number": 0 }, { "name": "EXPORT_ALL", "number": 1 }, { "name": "EXPORT_TOP_LEVEL", "number": 2 }, { "name": "LOCAL_ALL", "number": 3 }, { "name": "STRICT", "number": 4 }] }] }, { "name": "ProtoLimitsFeature", "enumType": [{ "name": "EnforceProtoLimits", "value": [{ "name": "PROTO_LIMITS_UNKNOWN", "number": 0 }, { "name": "LEGACY_NO_EXPLICIT_LIMITS", "number": 1 }, { "name": "PROTO_LIMITS2026", "number": 2 }] }] }], "enumType": [{ "name": "FieldPresence", "value": [{ "name": "FIELD_PRESENCE_UNKNOWN", "number": 0 }, { "name": "EXPLICIT", "number": 1 }, { "name": "IMPLICIT", "number": 2 }, { "name": "LEGACY_REQUIRED", "number": 3 }] }, { "name": "EnumType", "value": [{ "name": "ENUM_TYPE_UNKNOWN", "number": 0 }, { "name": "OPEN", "number": 1 }, { "name": "CLOSED", "number": 2 }] }, { "name": "RepeatedFieldEncoding", "value": [{ "name": "REPEATED_FIELD_ENCODING_UNKNOWN", "number": 0 }, { "name": "PACKED", "number": 1 }, { "name": "EXPANDED", "number": 2 }] }, { "name": "Utf8Validation", "value": [{ "name": "UTF8_VALIDATION_UNKNOWN", "number": 0 }, { "name": "VERIFY", "number": 2 }, { "name": "NONE", "number": 3 }] }, { "name": "MessageEncoding", "value": [{ "name": "MESSAGE_ENCODING_UNKNOWN", "number": 0 }, { "name": "LENGTH_PREFIXED", "number": 1 }, { "name": "DELIMITED", "number": 2 }] }, { "name": "JsonFormat", "value": [{ "name": "JSON_FORMAT_UNKNOWN", "number": 0 }, { "name": "ALLOW", "number": 1 }, { "name": "LEGACY_BEST_EFFORT", "number": 2 }] }, { "name": "EnforceNamingStyle", "value": [{ "name": "ENFORCE_NAMING_STYLE_UNKNOWN", "number": 0 }, { "name": "STYLE2024", "number": 1 }, { "name": "STYLE_LEGACY", "number": 2 }, { "name": "STYLE2026", "number": 3 }] }], "extensionRange": [{ "start": 1e3, "end": 9995 }, { "start": 9995, "end": 1e4 }, { "start": 1e4, "end": 10001 }] }, { "name": "FeatureSetDefaults", "field": [{ "name": "defaults", "number": 1, "type": 11, "label": 3, "typeName": ".google.protobuf.FeatureSetDefaults.FeatureSetEditionDefault" }, { "name": "minimum_edition", "number": 4, "type": 14, "label": 1, "typeName": ".google.protobuf.Edition" }, { "name": "maximum_edition", "number": 5, "type": 14, "label": 1, "typeName": ".google.protobuf.Edition" }], "nestedType": [{ "name": "FeatureSetEditionDefault", "field": [{ "name": "edition", "number": 3, "type": 14, "label": 1, "typeName": ".google.protobuf.Edition" }, { "name": "overridable_features", "number": 4, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }, { "name": "fixed_features", "number": 5, "type": 11, "label": 1, "typeName": ".google.protobuf.FeatureSet" }] }] }, { "name": "SourceCodeInfo", "field": [{ "name": "location", "number": 1, "type": 11, "label": 3, "typeName": ".google.protobuf.SourceCodeInfo.Location" }], "nestedType": [{ "name": "Location", "field": [{ "name": "path", "number": 1, "type": 5, "label": 3, "options": { "packed": true } }, { "name": "span", "number": 2, "type": 5, "label": 3, "options": { "packed": true } }, { "name": "leading_comments", "number": 3, "type": 9, "label": 1 }, { "name": "trailing_comments", "number": 4, "type": 9, "label": 1 }, { "name": "leading_detached_comments", "number": 6, "type": 9, "label": 3 }] }], "extensionRange": [{ "start": 536e6, "end": 536000001 }] }, { "name": "GeneratedCodeInfo", "field": [{ "name": "annotation", "number": 1, "type": 11, "label": 3, "typeName": ".google.protobuf.GeneratedCodeInfo.Annotation" }], "nestedType": [{ "name": "Annotation", "field": [{ "name": "path", "number": 1, "type": 5, "label": 3, "options": { "packed": true } }, { "name": "source_file", "number": 2, "type": 9, "label": 1 }, { "name": "begin", "number": 3, "type": 5, "label": 1 }, { "name": "end", "number": 4, "type": 5, "label": 1 }, { "name": "semantic", "number": 5, "type": 14, "label": 1, "typeName": ".google.protobuf.GeneratedCodeInfo.Annotation.Semantic" }], "enumType": [{ "name": "Semantic", "value": [{ "name": "NONE", "number": 0 }, { "name": "SET", "number": 1 }, { "name": "ALIAS", "number": 2 }] }] }] }], "enumType": [{ "name": "Edition", "value": [{ "name": "EDITION_UNKNOWN", "number": 0 }, { "name": "EDITION_LEGACY", "number": 900 }, { "name": "EDITION_PROTO2", "number": 998 }, { "name": "EDITION_PROTO3", "number": 999 }, { "name": "EDITION_2023", "number": 1e3 }, { "name": "EDITION_2024", "number": 1001 }, { "name": "EDITION_2026", "number": 1002 }, { "name": "EDITION_UNSTABLE", "number": 9999 }, { "name": "EDITION_1_TEST_ONLY", "number": 1 }, { "name": "EDITION_2_TEST_ONLY", "number": 2 }, { "name": "EDITION_99997_TEST_ONLY", "number": 99997 }, { "name": "EDITION_99998_TEST_ONLY", "number": 99998 }, { "name": "EDITION_99999_TEST_ONLY", "number": 99999 }, { "name": "EDITION_MAX", "number": 2147483647 }] }, { "name": "SymbolVisibility", "value": [{ "name": "VISIBILITY_UNSET", "number": 0 }, { "name": "VISIBILITY_LOCAL", "number": 1 }, { "name": "VISIBILITY_EXPORT", "number": 2 }] }] });
    FileDescriptorProtoSchema = /* @__PURE__ */ messageDesc(file_google_protobuf_descriptor, 1);
    (function(ExtensionRangeOptions_VerificationState2) {
      ExtensionRangeOptions_VerificationState2[ExtensionRangeOptions_VerificationState2["DECLARATION"] = 0] = "DECLARATION";
      ExtensionRangeOptions_VerificationState2[ExtensionRangeOptions_VerificationState2["UNVERIFIED"] = 1] = "UNVERIFIED";
    })(ExtensionRangeOptions_VerificationState || (ExtensionRangeOptions_VerificationState = {}));
    (function(FieldDescriptorProto_Type2) {
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["DOUBLE"] = 1] = "DOUBLE";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["FLOAT"] = 2] = "FLOAT";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["INT64"] = 3] = "INT64";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["UINT64"] = 4] = "UINT64";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["INT32"] = 5] = "INT32";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["FIXED64"] = 6] = "FIXED64";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["FIXED32"] = 7] = "FIXED32";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["BOOL"] = 8] = "BOOL";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["STRING"] = 9] = "STRING";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["GROUP"] = 10] = "GROUP";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["MESSAGE"] = 11] = "MESSAGE";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["BYTES"] = 12] = "BYTES";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["UINT32"] = 13] = "UINT32";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["ENUM"] = 14] = "ENUM";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["SFIXED32"] = 15] = "SFIXED32";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["SFIXED64"] = 16] = "SFIXED64";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["SINT32"] = 17] = "SINT32";
      FieldDescriptorProto_Type2[FieldDescriptorProto_Type2["SINT64"] = 18] = "SINT64";
    })(FieldDescriptorProto_Type || (FieldDescriptorProto_Type = {}));
    (function(FieldDescriptorProto_Label2) {
      FieldDescriptorProto_Label2[FieldDescriptorProto_Label2["OPTIONAL"] = 1] = "OPTIONAL";
      FieldDescriptorProto_Label2[FieldDescriptorProto_Label2["REPEATED"] = 3] = "REPEATED";
      FieldDescriptorProto_Label2[FieldDescriptorProto_Label2["REQUIRED"] = 2] = "REQUIRED";
    })(FieldDescriptorProto_Label || (FieldDescriptorProto_Label = {}));
    (function(FileOptions_OptimizeMode2) {
      FileOptions_OptimizeMode2[FileOptions_OptimizeMode2["SPEED"] = 1] = "SPEED";
      FileOptions_OptimizeMode2[FileOptions_OptimizeMode2["CODE_SIZE"] = 2] = "CODE_SIZE";
      FileOptions_OptimizeMode2[FileOptions_OptimizeMode2["LITE_RUNTIME"] = 3] = "LITE_RUNTIME";
    })(FileOptions_OptimizeMode || (FileOptions_OptimizeMode = {}));
    (function(FieldOptions_CType2) {
      FieldOptions_CType2[FieldOptions_CType2["STRING"] = 0] = "STRING";
      FieldOptions_CType2[FieldOptions_CType2["CORD"] = 1] = "CORD";
      FieldOptions_CType2[FieldOptions_CType2["STRING_PIECE"] = 2] = "STRING_PIECE";
    })(FieldOptions_CType || (FieldOptions_CType = {}));
    (function(FieldOptions_JSType2) {
      FieldOptions_JSType2[FieldOptions_JSType2["JS_NORMAL"] = 0] = "JS_NORMAL";
      FieldOptions_JSType2[FieldOptions_JSType2["JS_STRING"] = 1] = "JS_STRING";
      FieldOptions_JSType2[FieldOptions_JSType2["JS_NUMBER"] = 2] = "JS_NUMBER";
    })(FieldOptions_JSType || (FieldOptions_JSType = {}));
    (function(FieldOptions_OptionRetention2) {
      FieldOptions_OptionRetention2[FieldOptions_OptionRetention2["RETENTION_UNKNOWN"] = 0] = "RETENTION_UNKNOWN";
      FieldOptions_OptionRetention2[FieldOptions_OptionRetention2["RETENTION_RUNTIME"] = 1] = "RETENTION_RUNTIME";
      FieldOptions_OptionRetention2[FieldOptions_OptionRetention2["RETENTION_SOURCE"] = 2] = "RETENTION_SOURCE";
    })(FieldOptions_OptionRetention || (FieldOptions_OptionRetention = {}));
    (function(FieldOptions_OptionTargetType2) {
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_UNKNOWN"] = 0] = "TARGET_TYPE_UNKNOWN";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_FILE"] = 1] = "TARGET_TYPE_FILE";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_EXTENSION_RANGE"] = 2] = "TARGET_TYPE_EXTENSION_RANGE";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_MESSAGE"] = 3] = "TARGET_TYPE_MESSAGE";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_FIELD"] = 4] = "TARGET_TYPE_FIELD";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_ONEOF"] = 5] = "TARGET_TYPE_ONEOF";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_ENUM"] = 6] = "TARGET_TYPE_ENUM";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_ENUM_ENTRY"] = 7] = "TARGET_TYPE_ENUM_ENTRY";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_SERVICE"] = 8] = "TARGET_TYPE_SERVICE";
      FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2["TARGET_TYPE_METHOD"] = 9] = "TARGET_TYPE_METHOD";
    })(FieldOptions_OptionTargetType || (FieldOptions_OptionTargetType = {}));
    (function(MethodOptions_IdempotencyLevel2) {
      MethodOptions_IdempotencyLevel2[MethodOptions_IdempotencyLevel2["IDEMPOTENCY_UNKNOWN"] = 0] = "IDEMPOTENCY_UNKNOWN";
      MethodOptions_IdempotencyLevel2[MethodOptions_IdempotencyLevel2["NO_SIDE_EFFECTS"] = 1] = "NO_SIDE_EFFECTS";
      MethodOptions_IdempotencyLevel2[MethodOptions_IdempotencyLevel2["IDEMPOTENT"] = 2] = "IDEMPOTENT";
    })(MethodOptions_IdempotencyLevel || (MethodOptions_IdempotencyLevel = {}));
    (function(FeatureSet_VisibilityFeature_DefaultSymbolVisibility2) {
      FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2["DEFAULT_SYMBOL_VISIBILITY_UNKNOWN"] = 0] = "DEFAULT_SYMBOL_VISIBILITY_UNKNOWN";
      FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2["EXPORT_ALL"] = 1] = "EXPORT_ALL";
      FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2["EXPORT_TOP_LEVEL"] = 2] = "EXPORT_TOP_LEVEL";
      FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2["LOCAL_ALL"] = 3] = "LOCAL_ALL";
      FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2["STRICT"] = 4] = "STRICT";
    })(FeatureSet_VisibilityFeature_DefaultSymbolVisibility || (FeatureSet_VisibilityFeature_DefaultSymbolVisibility = {}));
    (function(FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2) {
      FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2[FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2["PROTO_LIMITS_UNKNOWN"] = 0] = "PROTO_LIMITS_UNKNOWN";
      FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2[FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2["LEGACY_NO_EXPLICIT_LIMITS"] = 1] = "LEGACY_NO_EXPLICIT_LIMITS";
      FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2[FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2["PROTO_LIMITS2026"] = 2] = "PROTO_LIMITS2026";
    })(FeatureSet_ProtoLimitsFeature_EnforceProtoLimits || (FeatureSet_ProtoLimitsFeature_EnforceProtoLimits = {}));
    (function(FeatureSet_FieldPresence2) {
      FeatureSet_FieldPresence2[FeatureSet_FieldPresence2["FIELD_PRESENCE_UNKNOWN"] = 0] = "FIELD_PRESENCE_UNKNOWN";
      FeatureSet_FieldPresence2[FeatureSet_FieldPresence2["EXPLICIT"] = 1] = "EXPLICIT";
      FeatureSet_FieldPresence2[FeatureSet_FieldPresence2["IMPLICIT"] = 2] = "IMPLICIT";
      FeatureSet_FieldPresence2[FeatureSet_FieldPresence2["LEGACY_REQUIRED"] = 3] = "LEGACY_REQUIRED";
    })(FeatureSet_FieldPresence || (FeatureSet_FieldPresence = {}));
    (function(FeatureSet_EnumType2) {
      FeatureSet_EnumType2[FeatureSet_EnumType2["ENUM_TYPE_UNKNOWN"] = 0] = "ENUM_TYPE_UNKNOWN";
      FeatureSet_EnumType2[FeatureSet_EnumType2["OPEN"] = 1] = "OPEN";
      FeatureSet_EnumType2[FeatureSet_EnumType2["CLOSED"] = 2] = "CLOSED";
    })(FeatureSet_EnumType || (FeatureSet_EnumType = {}));
    (function(FeatureSet_RepeatedFieldEncoding2) {
      FeatureSet_RepeatedFieldEncoding2[FeatureSet_RepeatedFieldEncoding2["REPEATED_FIELD_ENCODING_UNKNOWN"] = 0] = "REPEATED_FIELD_ENCODING_UNKNOWN";
      FeatureSet_RepeatedFieldEncoding2[FeatureSet_RepeatedFieldEncoding2["PACKED"] = 1] = "PACKED";
      FeatureSet_RepeatedFieldEncoding2[FeatureSet_RepeatedFieldEncoding2["EXPANDED"] = 2] = "EXPANDED";
    })(FeatureSet_RepeatedFieldEncoding || (FeatureSet_RepeatedFieldEncoding = {}));
    (function(FeatureSet_Utf8Validation2) {
      FeatureSet_Utf8Validation2[FeatureSet_Utf8Validation2["UTF8_VALIDATION_UNKNOWN"] = 0] = "UTF8_VALIDATION_UNKNOWN";
      FeatureSet_Utf8Validation2[FeatureSet_Utf8Validation2["VERIFY"] = 2] = "VERIFY";
      FeatureSet_Utf8Validation2[FeatureSet_Utf8Validation2["NONE"] = 3] = "NONE";
    })(FeatureSet_Utf8Validation || (FeatureSet_Utf8Validation = {}));
    (function(FeatureSet_MessageEncoding2) {
      FeatureSet_MessageEncoding2[FeatureSet_MessageEncoding2["MESSAGE_ENCODING_UNKNOWN"] = 0] = "MESSAGE_ENCODING_UNKNOWN";
      FeatureSet_MessageEncoding2[FeatureSet_MessageEncoding2["LENGTH_PREFIXED"] = 1] = "LENGTH_PREFIXED";
      FeatureSet_MessageEncoding2[FeatureSet_MessageEncoding2["DELIMITED"] = 2] = "DELIMITED";
    })(FeatureSet_MessageEncoding || (FeatureSet_MessageEncoding = {}));
    (function(FeatureSet_JsonFormat2) {
      FeatureSet_JsonFormat2[FeatureSet_JsonFormat2["JSON_FORMAT_UNKNOWN"] = 0] = "JSON_FORMAT_UNKNOWN";
      FeatureSet_JsonFormat2[FeatureSet_JsonFormat2["ALLOW"] = 1] = "ALLOW";
      FeatureSet_JsonFormat2[FeatureSet_JsonFormat2["LEGACY_BEST_EFFORT"] = 2] = "LEGACY_BEST_EFFORT";
    })(FeatureSet_JsonFormat || (FeatureSet_JsonFormat = {}));
    (function(FeatureSet_EnforceNamingStyle2) {
      FeatureSet_EnforceNamingStyle2[FeatureSet_EnforceNamingStyle2["ENFORCE_NAMING_STYLE_UNKNOWN"] = 0] = "ENFORCE_NAMING_STYLE_UNKNOWN";
      FeatureSet_EnforceNamingStyle2[FeatureSet_EnforceNamingStyle2["STYLE2024"] = 1] = "STYLE2024";
      FeatureSet_EnforceNamingStyle2[FeatureSet_EnforceNamingStyle2["STYLE_LEGACY"] = 2] = "STYLE_LEGACY";
      FeatureSet_EnforceNamingStyle2[FeatureSet_EnforceNamingStyle2["STYLE2026"] = 3] = "STYLE2026";
    })(FeatureSet_EnforceNamingStyle || (FeatureSet_EnforceNamingStyle = {}));
    (function(GeneratedCodeInfo_Annotation_Semantic2) {
      GeneratedCodeInfo_Annotation_Semantic2[GeneratedCodeInfo_Annotation_Semantic2["NONE"] = 0] = "NONE";
      GeneratedCodeInfo_Annotation_Semantic2[GeneratedCodeInfo_Annotation_Semantic2["SET"] = 1] = "SET";
      GeneratedCodeInfo_Annotation_Semantic2[GeneratedCodeInfo_Annotation_Semantic2["ALIAS"] = 2] = "ALIAS";
    })(GeneratedCodeInfo_Annotation_Semantic || (GeneratedCodeInfo_Annotation_Semantic = {}));
    (function(Edition2) {
      Edition2[Edition2["EDITION_UNKNOWN"] = 0] = "EDITION_UNKNOWN";
      Edition2[Edition2["EDITION_LEGACY"] = 900] = "EDITION_LEGACY";
      Edition2[Edition2["EDITION_PROTO2"] = 998] = "EDITION_PROTO2";
      Edition2[Edition2["EDITION_PROTO3"] = 999] = "EDITION_PROTO3";
      Edition2[Edition2["EDITION_2023"] = 1e3] = "EDITION_2023";
      Edition2[Edition2["EDITION_2024"] = 1001] = "EDITION_2024";
      Edition2[Edition2["EDITION_2026"] = 1002] = "EDITION_2026";
      Edition2[Edition2["EDITION_UNSTABLE"] = 9999] = "EDITION_UNSTABLE";
      Edition2[Edition2["EDITION_1_TEST_ONLY"] = 1] = "EDITION_1_TEST_ONLY";
      Edition2[Edition2["EDITION_2_TEST_ONLY"] = 2] = "EDITION_2_TEST_ONLY";
      Edition2[Edition2["EDITION_99997_TEST_ONLY"] = 99997] = "EDITION_99997_TEST_ONLY";
      Edition2[Edition2["EDITION_99998_TEST_ONLY"] = 99998] = "EDITION_99998_TEST_ONLY";
      Edition2[Edition2["EDITION_99999_TEST_ONLY"] = 99999] = "EDITION_99999_TEST_ONLY";
      Edition2[Edition2["EDITION_MAX"] = 2147483647] = "EDITION_MAX";
    })(Edition || (Edition = {}));
    (function(SymbolVisibility2) {
      SymbolVisibility2[SymbolVisibility2["VISIBILITY_UNSET"] = 0] = "VISIBILITY_UNSET";
      SymbolVisibility2[SymbolVisibility2["VISIBILITY_LOCAL"] = 1] = "VISIBILITY_LOCAL";
      SymbolVisibility2[SymbolVisibility2["VISIBILITY_EXPORT"] = 2] = "VISIBILITY_EXPORT";
    })(SymbolVisibility || (SymbolVisibility = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/embed.js
var init_embed = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/embed.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/extension.js
var init_extension = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/extension.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/from-binary.js
function makeReadContext(options2) {
  return Object.assign(Object.assign({ readUnknownFields: true, recursionLimit: 100 }, options2), { depth: 0 });
}
function fromBinary(schema, bytes4, options2) {
  const message = create(schema);
  compiledReader(schema).read(message, new BinaryReader(bytes4), makeReadContext(options2), bytes4.byteLength);
  return message;
}
function compiledReader(desc) {
  let compiled = compiledReaders.get(desc);
  if (compiled === void 0) {
    compiled = compileMessage2(desc);
  }
  return compiled;
}
function compileMessage2(desc) {
  const descString = String(desc);
  const fieldReaders = /* @__PURE__ */ new Map();
  const compiled = {
    read: compileMessageReader(descString, fieldReaders),
    readGroup: compileGroupReader(descString, fieldReaders)
  };
  compiledReaders.set(desc, compiled);
  for (const field3 of desc.fields) {
    fieldReaders.set(field3.number, compileFieldReader(field3));
  }
  return compiled;
}
function compileMessageReader(descString, fieldReaders) {
  return (message, reader, ctx, length) => {
    var _a;
    if (++ctx.depth > ctx.recursionLimit) {
      throw new Error(`cannot decode ${descString} from binary: maximum recursion depth of ${ctx.recursionLimit} reached`);
    }
    const end = reader.pos + length;
    const unknownFields = (_a = message.$unknown) !== null && _a !== void 0 ? _a : [];
    while (reader.pos < end) {
      const [fieldNo, wireType] = reader.tag();
      const fieldReader = fieldReaders.get(fieldNo);
      if (fieldReader === void 0) {
        const data = reader.skip(wireType, fieldNo, ctx.recursionLimit - ctx.depth);
        if (ctx.readUnknownFields) {
          unknownFields.push({ no: fieldNo, wireType, data });
        }
        continue;
      }
      fieldReader(message, reader, ctx, wireType);
    }
    if (unknownFields.length > 0) {
      message.$unknown = unknownFields;
    }
    ctx.depth--;
  };
}
function compileGroupReader(descString, fieldReaders) {
  return (message, reader, ctx, fieldNo) => {
    var _a;
    if (++ctx.depth > ctx.recursionLimit) {
      throw new Error(`cannot decode ${descString} from binary: maximum recursion depth of ${ctx.recursionLimit} reached`);
    }
    let recordFieldNo;
    let wireType;
    const unknownFields = (_a = message.$unknown) !== null && _a !== void 0 ? _a : [];
    while (reader.pos < reader.len) {
      [recordFieldNo, wireType] = reader.tag();
      if (wireType == WireType.EndGroup) {
        break;
      }
      const fieldReader = fieldReaders.get(recordFieldNo);
      if (fieldReader === void 0) {
        const data = reader.skip(wireType, recordFieldNo, ctx.recursionLimit - ctx.depth);
        if (ctx.readUnknownFields) {
          unknownFields.push({ no: recordFieldNo, wireType, data });
        }
        continue;
      }
      fieldReader(message, reader, ctx, wireType);
    }
    if (wireType != WireType.EndGroup || recordFieldNo !== fieldNo) {
      throw new Error("invalid end group tag");
    }
    if (unknownFields.length > 0) {
      message.$unknown = unknownFields;
    }
    ctx.depth--;
  };
}
function readField(message, reader, field3, wireType, ctx) {
  compileFieldReader(field3)(message[unsafeLocal], reader, ctx, wireType);
}
function compileFieldReader(field3) {
  switch (field3.fieldKind) {
    case "scalar":
      return compileScalarFieldReader(field3);
    case "enum":
      return compileEnumFieldReader(field3);
    case "message":
      return compileMessageFieldReader(field3);
    case "list":
      return compileListFieldReader(field3);
    case "map":
      return compileMapFieldReader(field3);
  }
}
function compileScalarFieldReader(field3) {
  const readScalar = compileScalarReader(field3.scalar, field3.utf8Validation, field3.longAsString);
  const localName = field3.localName;
  if (field3.oneof) {
    const oneofLocalName = field3.oneof.localName;
    return (message, reader) => {
      message[oneofLocalName] = {
        case: localName,
        value: readScalar(reader)
      };
    };
  }
  return (message, reader) => {
    message[localName] = readScalar(reader);
  };
}
function compileEnumFieldReader(field3) {
  var _a;
  const localName = field3.localName;
  const oneofLocalName = (_a = field3.oneof) === null || _a === void 0 ? void 0 : _a.localName;
  if (field3.enum.open) {
    if (oneofLocalName !== void 0) {
      return (message, reader) => {
        message[oneofLocalName] = { case: localName, value: reader.int32() };
      };
    }
    return (message, reader) => {
      message[localName] = reader.int32();
    };
  }
  const values = field3.enum.values;
  const fieldNo = field3.number;
  return (message, reader, ctx, wireType) => {
    var _a2;
    const val = reader.int32();
    if (values.some((v) => v.number === val)) {
      if (oneofLocalName !== void 0) {
        message[oneofLocalName] = { case: localName, value: val };
      } else {
        message[localName] = val;
      }
    } else if (ctx.readUnknownFields) {
      const bytes4 = [];
      varint32write(val, bytes4);
      const unknownFields = (_a2 = message.$unknown) !== null && _a2 !== void 0 ? _a2 : [];
      unknownFields.push({
        no: fieldNo,
        wireType,
        data: new Uint8Array(bytes4)
      });
      message.$unknown = unknownFields;
    }
  };
}
function compileMessageFieldReader(field3) {
  const localName = field3.localName;
  const { toMessage, toLocal } = localMessageMapper(field3);
  const readChild = compileChildReader(field3);
  if (field3.oneof) {
    const oneofLocalName = field3.oneof.localName;
    return (message, reader, ctx) => {
      const oneof = message[oneofLocalName];
      const child = toMessage(oneof.case === localName ? oneof.value : void 0);
      readChild(child, reader, ctx);
      message[oneofLocalName] = { case: localName, value: toLocal(child) };
    };
  }
  return (message, reader, ctx) => {
    const child = toMessage(message[localName]);
    readChild(child, reader, ctx);
    message[localName] = toLocal(child);
  };
}
function compileChildReader(field3) {
  const compiledChild = compiledReader(field3.message);
  if (field3.delimitedEncoding) {
    const fieldNo = field3.number;
    return (child, reader, ctx) => compiledChild.readGroup(child, reader, ctx, fieldNo);
  }
  return (child, reader, ctx) => compiledChild.read(child, reader, ctx, reader.uint32());
}
function compileListFieldReader(field3) {
  const localName = field3.localName;
  if (field3.listKind == "message") {
    const { toMessage, toLocal } = localMessageMapper(field3);
    const readChild = compileChildReader(field3);
    return (message, reader, ctx) => {
      const child = toMessage(void 0);
      readChild(child, reader, ctx);
      message[localName].push(toLocal(child));
    };
  }
  const scalarType = field3.listKind == "enum" ? ScalarType.INT32 : field3.scalar;
  const longAsString = field3.listKind == "scalar" ? field3.longAsString : false;
  const readScalar = compileScalarReader(scalarType, field3.utf8Validation, longAsString);
  const packedPossible = scalarType != ScalarType.STRING && scalarType != ScalarType.BYTES;
  return (message, reader, ctx, wireType) => {
    const items = message[localName];
    if (wireType == WireType.LengthDelimited && packedPossible) {
      const end = reader.uint32() + reader.pos;
      while (reader.pos < end) {
        items.push(readScalar(reader));
      }
    } else {
      items.push(readScalar(reader));
    }
  };
}
function compileMapFieldReader(field3) {
  const localName = field3.localName;
  const readKey = compileScalarReader(field3.mapKey, field3.utf8Validation, false);
  const keyZero = scalarZeroValue(field3.mapKey, false);
  let readValue;
  let valueDefault;
  switch (field3.mapKind) {
    case "scalar": {
      const scalar2 = field3.scalar;
      const readScalar = compileScalarReader(scalar2, field3.utf8Validation, false);
      readValue = (reader) => readScalar(reader);
      if (scalar2 == ScalarType.BYTES) {
        valueDefault = () => new Uint8Array(0);
      } else {
        const zero = scalarZeroValue(scalar2, false);
        valueDefault = () => zero;
      }
      break;
    }
    case "enum": {
      const zero = field3.enum.values[0].number;
      readValue = (reader) => reader.int32();
      valueDefault = () => zero;
      break;
    }
    case "message": {
      const { toMessage, toLocal } = localMessageMapper(field3);
      const readChild = compiledReader(field3.message).read;
      readValue = (reader, ctx, existing) => {
        const child = toMessage(existing);
        readChild(child, reader, ctx, reader.uint32());
        return toLocal(child);
      };
      valueDefault = () => toLocal(toMessage(void 0));
      break;
    }
  }
  return (message, reader, ctx) => {
    const record = message[localName];
    let key4;
    let val;
    const len = reader.uint32();
    const end = reader.pos + len;
    while (reader.pos < end) {
      const [fieldNo] = reader.tag();
      switch (fieldNo) {
        case 1:
          key4 = readKey(reader);
          break;
        case 2:
          val = readValue(reader, ctx, val);
          break;
      }
    }
    if (key4 === void 0) {
      key4 = keyZero;
    }
    if (val === void 0) {
      val = valueDefault();
    }
    setOwn(record, key4, val);
  };
}
function compileScalarReader(type, utf8Validation, longAsString) {
  switch (type) {
    case ScalarType.STRING:
      return (reader) => reader.string(utf8Validation);
    case ScalarType.BOOL:
      return (reader) => reader.bool();
    case ScalarType.DOUBLE:
      return (reader) => reader.double();
    case ScalarType.FLOAT:
      return (reader) => reader.float();
    case ScalarType.INT32:
      return (reader) => reader.int32();
    case ScalarType.INT64:
      if (longAsString) {
        return (reader) => String(reader.int64());
      }
      return (reader) => reader.int64();
    case ScalarType.UINT64:
      if (longAsString) {
        return (reader) => String(reader.uint64());
      }
      return (reader) => reader.uint64();
    case ScalarType.FIXED64:
      if (longAsString) {
        return (reader) => String(reader.fixed64());
      }
      return (reader) => reader.fixed64();
    case ScalarType.BYTES:
      return (reader) => reader.bytes();
    case ScalarType.FIXED32:
      return (reader) => reader.fixed32();
    case ScalarType.SFIXED32:
      return (reader) => reader.sfixed32();
    case ScalarType.SFIXED64:
      if (longAsString) {
        return (reader) => String(reader.sfixed64());
      }
      return (reader) => reader.sfixed64();
    case ScalarType.SINT64:
      if (longAsString) {
        return (reader) => String(reader.sint64());
      }
      return (reader) => reader.sint64();
    case ScalarType.UINT32:
      return (reader) => reader.uint32();
    case ScalarType.SINT32:
      return (reader) => reader.sint32();
  }
}
var compiledReaders;
var init_from_binary = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/from-binary.js"() {
    init_descriptors();
    init_scalar();
    init_unsafe();
    init_message();
    init_create();
    init_binary_encoding();
    init_varint();
    compiledReaders = /* @__PURE__ */ new WeakMap();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/file.js
function fileDesc(b64, imports) {
  var _a;
  const root = fromBinary(FileDescriptorProtoSchema, base64Decode(b64));
  root.messageType.forEach(restoreJsonNames);
  root.dependency = (_a = imports === null || imports === void 0 ? void 0 : imports.map((f) => f.proto.name)) !== null && _a !== void 0 ? _a : [];
  const reg = createFileRegistry(root, (protoFileName) => imports === null || imports === void 0 ? void 0 : imports.find((f) => f.proto.name === protoFileName));
  return reg.getFile(root.name);
}
var init_file = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/file.js"() {
    init_base64_encoding();
    init_descriptor_pb();
    init_registry();
    init_restore_json_names();
    init_from_binary();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/service.js
function serviceDesc(file, path3, ...paths) {
  if (paths.length > 0) {
    throw new Error();
  }
  return file.services[path3];
}
var init_service = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/service.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/symbols.js
var packageName, legacyWktBarrel, wktPublicImportPaths, symbols;
var init_symbols = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/symbols.js"() {
    packageName = "@bufbuild/protobuf";
    legacyWktBarrel = packageName + "/wkt";
    wktPublicImportPaths = {
      "google/protobuf/compiler/plugin.proto": legacyWktBarrel,
      "google/protobuf/any.proto": legacyWktBarrel,
      "google/protobuf/api.proto": packageName + "/wkt/google/protobuf/api_pb.js",
      "google/protobuf/c_sharp_features.proto": packageName + "/wkt/google/protobuf/c_sharp_features_pb.js",
      "google/protobuf/cpp_features.proto": packageName + "/wkt/google/protobuf/cpp_features_pb.js",
      "google/protobuf/cpp_file_options.proto": packageName + "/wkt/google/protobuf/cpp_file_options_pb.js",
      "google/protobuf/cpp_options.proto": packageName + "/wkt/google/protobuf/cpp_options_pb.js",
      "google/protobuf/descriptor.proto": legacyWktBarrel,
      "google/protobuf/duration.proto": legacyWktBarrel,
      "google/protobuf/empty.proto": legacyWktBarrel,
      "google/protobuf/field_mask.proto": legacyWktBarrel,
      "google/protobuf/go_features.proto": packageName + "/wkt/google/protobuf/go_features_pb.js",
      "google/protobuf/java_features.proto": packageName + "/wkt/google/protobuf/java_features_pb.js",
      "google/protobuf/json_enumvalue_options.proto": packageName + "/wkt/google/protobuf/json_enumvalue_options_pb.js",
      "google/protobuf/json_options.proto": packageName + "/wkt/google/protobuf/json_options_pb.js",
      "google/protobuf/source_context.proto": packageName + "/wkt/google/protobuf/source_context_pb.js",
      "google/protobuf/struct.proto": legacyWktBarrel,
      "google/protobuf/timestamp.proto": legacyWktBarrel,
      "google/protobuf/type.proto": packageName + "/wkt/google/protobuf/type_pb.js",
      "google/protobuf/wrappers.proto": legacyWktBarrel
    };
    symbols = {
      isMessage: { typeOnly: false, bootstrapWktFrom: "../is-message.js", from: packageName },
      Message: { typeOnly: true, bootstrapWktFrom: "../types.js", from: packageName },
      create: { typeOnly: false, bootstrapWktFrom: "../create.js", from: packageName },
      fromJson: { typeOnly: false, bootstrapWktFrom: "../from-json.js", from: packageName },
      fromJsonString: { typeOnly: false, bootstrapWktFrom: "../from-json.js", from: packageName },
      fromBinary: { typeOnly: false, bootstrapWktFrom: "../from-binary.js", from: packageName },
      toBinary: { typeOnly: false, bootstrapWktFrom: "../to-binary.js", from: packageName },
      toJson: { typeOnly: false, bootstrapWktFrom: "../to-json.js", from: packageName },
      toJsonString: { typeOnly: false, bootstrapWktFrom: "../to-json.js", from: packageName },
      protoInt64: { typeOnly: false, bootstrapWktFrom: "../proto-int64.js", from: packageName },
      JsonValue: { typeOnly: true, bootstrapWktFrom: "../json-value.js", from: packageName },
      JsonObject: { typeOnly: true, bootstrapWktFrom: "../json-value.js", from: packageName },
      UnknownEnum: { typeOnly: true, bootstrapWktFrom: "../types.js", from: packageName },
      codegen: {
        boot: { typeOnly: false, bootstrapWktFrom: "../codegenv2/boot.js", from: packageName + "/codegenv2" },
        fileDesc: { typeOnly: false, bootstrapWktFrom: "../codegenv2/file.js", from: packageName + "/codegenv2" },
        enumDesc: { typeOnly: false, bootstrapWktFrom: "../codegenv2/enum.js", from: packageName + "/codegenv2" },
        extDesc: { typeOnly: false, bootstrapWktFrom: "../codegenv2/extension.js", from: packageName + "/codegenv2" },
        messageDesc: { typeOnly: false, bootstrapWktFrom: "../codegenv2/message.js", from: packageName + "/codegenv2" },
        serviceDesc: { typeOnly: false, bootstrapWktFrom: "../codegenv2/service.js", from: packageName + "/codegenv2" },
        tsEnum: { typeOnly: false, bootstrapWktFrom: "../codegenv2/enum.js", from: packageName + "/codegenv2" },
        objEnum: { typeOnly: false, bootstrapWktFrom: "../codegenv2/enum.js", from: packageName + "/codegenv2" },
        GenFile: { typeOnly: true, bootstrapWktFrom: "../codegenv2/types.js", from: packageName + "/codegenv2" },
        GenEnum: { typeOnly: true, bootstrapWktFrom: "../codegenv2/types.js", from: packageName + "/codegenv2" },
        GenExtension: { typeOnly: true, bootstrapWktFrom: "../codegenv2/types.js", from: packageName + "/codegenv2" },
        GenMessage: { typeOnly: true, bootstrapWktFrom: "../codegenv2/types.js", from: packageName + "/codegenv2" },
        GenService: { typeOnly: true, bootstrapWktFrom: "../codegenv2/types.js", from: packageName + "/codegenv2" }
      }
    };
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/scalar.js
var init_scalar2 = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/scalar.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/types.js
var init_types = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/types.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/index.js
var init_codegenv2 = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/index.js"() {
    init_boot();
    init_embed();
    init_enum();
    init_extension();
    init_file();
    init_message2();
    init_service();
    init_symbols();
    init_scalar2();
    init_types();
  }
});

// demo/web/src/gen/turbo_typed_annotations_pb.ts
var file_turbo_typed_annotations, TypedAnnotationSchema, LayerWireStatus, LayerErrorKind;
var init_turbo_typed_annotations_pb = __esm({
  "demo/web/src/gen/turbo_typed_annotations_pb.ts"() {
    "use strict";
    init_codegenv2();
    file_turbo_typed_annotations = /* @__PURE__ */ fileDesc("Ch10dXJib190eXBlZF9hbm5vdGF0aW9ucy5wcm90bxIPdHVyYm8ucmVzdWx0LnYxIjgKCE1vZGVsUmVmEgoKAmlkGAEgASgJEhAKCHJldmlzaW9uGAIgASgJEg4KBnNoYTI1NhgDIAEoCSKjAQoKTGF5ZXJFcnJvchItCgRraW5kGAEgASgOMh8udHVyYm8ucmVzdWx0LnYxLkxheWVyRXJyb3JLaW5kEhIKCnR1cmJvX2NvZGUYAiABKAUSNQoFbGF5ZXIYAyABKAsyIS50dXJiby5yZXN1bHQudjEuTGF5ZXJJbnN0YW5jZVJlZkgAiAEBEhEKCWFubm90YXRvchgEIAEoCUIICgZfbGF5ZXIiwQEKCFZpZXdJbmZvEhAKCGluc3RhbmNlGAEgASgJEjAKBnN0YXR1cxgCIAEoDjIgLnR1cmJvLnJlc3VsdC52MS5MYXllcldpcmVTdGF0dXMSEQoJYW5ub3RhdG9yGAQgASgJEg4KBnBhcmVudBgFIAEoCRIvCgVlcnJvchgGIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5MYXllckVycm9ySACIAQFCCAoGX2Vycm9ySgQIAxAEUg1zdGF0dXNfZGV0YWlsIr4CChtJbnNwZWN0RG9jdW1lbnRHcmFwaFJlcXVlc3QSDgoGZG9jX2lkGAEgASgJEg0KBWdyYXBoGAIgASgMEgwKBHZpZXcYAyABKA0SLAoHb2Zmc2V0cxgEIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEjMKB2JpbmRpbmcYBSABKAsyHS50dXJiby5yZXN1bHQudjEuSW5wdXRCaW5kaW5nSACIAQESFQoNb3BlcmF0aW9uX2tleRgGIAEoCRI1CgpwaWlfb3V0cHV0GAcgASgLMiEudHVyYm8ucmVzdWx0LnYxLlBpaU91dHB1dE9wdGlvbnMSNQoKcGlpX3BvbGljeRgIIAEoCzIhLnR1cmJvLnJlc3VsdC52MS5QaWlSZWxlYXNlUG9saWN5QgoKCF9iaW5kaW5nIj4KEFBpaVJlbGVhc2VQb2xpY3kSEAoGaW5saW5lGAEgASgMSAASDgoEbmFtZRgCIAEoCUgAQggKBnBvbGljeSJhCgxJbnB1dEJpbmRpbmcSFwoPc291cmNlX3JldmlzaW9uGAEgASgJEhkKEXBhcnNlX2FydGlmYWN0X2lkGAIgASgJEh0KFXBhcnNlX2FydGlmYWN0X2RpZ2VzdBgDIAEoDCK2AQoNSW5wdXRJZGVudGl0eRIzCgdiaW5kaW5nGAEgASgLMh0udHVyYm8ucmVzdWx0LnYxLklucHV0QmluZGluZ0gAiAEBEhgKEHJhd19ieXRlc19kaWdlc3QYAiABKAwSFQoNcmF3X2J5dGVzX2xlbhgDIAEoBBIaChJzb3VyY2VfdGV4dF9kaWdlc3QYBCABKAwSFwoPc291cmNlX3RleHRfbGVuGAUgASgNQgoKCF9iaW5kaW5nIpMBCg5SZXN1bHRJZGVudGl0eRIRCglyZXN1bHRfaWQYASABKAkSFgoOY29udGVudF9kaWdlc3QYAiABKAwSFwoPZ3JhcGhfYnl0ZXNfbGVuGAMgASgEEhwKFGdyYXBoX2Zvcm1hdF92ZXJzaW9uGAQgASgNEh8KF2VudmVsb3BlX3NjaGVtYV92ZXJzaW9uGAUgASgNIjMKEExheWVySW5zdGFuY2VSZWYSDQoFbGF5ZXIYASABKAkSEAoIaW5zdGFuY2UYAiABKAkixQIKD0xheWVyUHJvdmVuYW5jZRINCgVsYXllchgBIAEoCRIQCghpbnN0YW5jZRgCIAEoCRIRCgltb2RlbF9yZWYYAyABKAkSGQoRcHJvdmVuYW5jZV9kaWdlc3QYBCABKAwSGwoOY29udGVudF9kaWdlc3QYBSABKAxIAIgBARIiChVpbnB1dF9zbmFwc2hvdF9kaWdlc3QYBiABKAxIAYgBARIUCgxjb2RlY19zY2hlbWEYByABKA0SMAoFcmVhZHMYCCADKAsyIS50dXJiby5yZXN1bHQudjEuTGF5ZXJJbnN0YW5jZVJlZhItCgJvbhgJIAMoCzIhLnR1cmJvLnJlc3VsdC52MS5MYXllckluc3RhbmNlUmVmQhEKD19jb250ZW50X2RpZ2VzdEIYChZfaW5wdXRfc25hcHNob3RfZGlnZXN0In8KCVNjb3BlZFJlZhIRCglyZXN1bHRfaWQYASABKAkSDQoFbGF5ZXIYAiABKAkSEAoIaW5zdGFuY2UYAyABKAkSDQoFaW5kZXgYBCABKA0SFQoNdmlld19pbnN0YW5jZRgFIAEoCRIYChB2aWV3X3RleHRfZGlnZXN0GAYgASgMIm4KB0VkaXRSdW4SFAoMcGFyZW50X3N0YXJ0GAEgASgNEhQKDHBhcmVudF93aWR0aBgCIAEoDRITCgtjaGlsZF9zdGFydBgDIAEoDRITCgtjaGlsZF93aWR0aBgEIAEoDRINCgVjb3VudBgFIAEoDSKvAQoJVmlld0NoYWluEgwKBHZpZXcYASABKA0SEAoIaW5zdGFuY2UYAiABKAkSEwoGcGFyZW50GAMgASgNSACIAQESEwoLdGV4dF9kaWdlc3QYBCABKAwSEAoIdGV4dF9sZW4YBSABKA0SEgoKZWRpdF9jb3VudBgGIAEoDRInCgVlZGl0cxgHIAMoCzIYLnR1cmJvLnJlc3VsdC52MS5FZGl0UnVuQgkKB19wYXJlbnQiWgoNSW5saW5lTWFwcGluZxIeChZtYXBwaW5nX3NjaGVtYV92ZXJzaW9uGAEgASgNEikKBXZpZXdzGAIgAygLMhoudHVyYm8ucmVzdWx0LnYxLlZpZXdDaGFpbiJdCg5NYXBwaW5nUGF5bG9hZBIwCgZpbmxpbmUYASABKAsyHi50dXJiby5yZXN1bHQudjEuSW5saW5lTWFwcGluZ0gAQgkKB3BheWxvYWRKBAgCEANSCGFydGlmYWN0IicKCUJ5dGVSYW5nZRINCgVzdGFydBgBIAEoDRILCgNlbmQYAiABKA0iKgoLRGV0ZWN0b3JSZWYSCgoCaWQYASABKAkSDwoHdmVyc2lvbhgCIAEoCSKuAwoMTGF5ZXJSZWNlaXB0Eg0KBWxheWVyGAEgASgJEhAKCGluc3RhbmNlGAIgASgJEjEKBnN0YXR1cxgDIAEoDjIhLnR1cmJvLnJlc3VsdC52MS5Qcm9jZXNzaW5nU3RhdHVzEhIKCml0ZW1fY291bnQYBCABKA0SLAoIYXNzZXNzZWQYBSADKAsyGi50dXJiby5yZXN1bHQudjEuQnl0ZVJhbmdlEi8KCXJlcXVlc3RlZBgGIAMoCzIcLnR1cmJvLnJlc3VsdC52MS5EZXRlY3RvclJlZhIuCghleGVjdXRlZBgHIAMoCzIcLnR1cmJvLnJlc3VsdC52MS5EZXRlY3RvclJlZhI2Cgt0cnVuY2F0aW9ucxgIIAMoDjIhLnR1cmJvLnJlc3VsdC52MS5UcnVuY2F0aW9uUmVhc29uEi8KBWVycm9yGAkgASgLMhsudHVyYm8ucmVzdWx0LnYxLkxheWVyRXJyb3JIAIgBARIeChFwcm92ZW5hbmNlX2RpZ2VzdBgKIAEoDEgBiAEBQggKBl9lcnJvckIUChJfcHJvdmVuYW5jZV9kaWdlc3QijAMKEVByb2Nlc3NpbmdSZWNlaXB0Eh4KFnJlY2VpcHRfc2NoZW1hX3ZlcnNpb24YASABKA0SFQoNb3BlcmF0aW9uX2tleRgCIAEoCRISCgphdHRlbXB0X2lkGAMgASgJEi0KBWlucHV0GAQgASgLMh4udHVyYm8ucmVzdWx0LnYxLklucHV0SWRlbnRpdHkSNAoGcmVzdWx0GAUgASgLMh8udHVyYm8ucmVzdWx0LnYxLlJlc3VsdElkZW50aXR5SACIAQESMQoGc3RhdHVzGAYgASgOMiEudHVyYm8ucmVzdWx0LnYxLlByb2Nlc3NpbmdTdGF0dXMSEgoKaXRlbV9jb3VudBgHIAEoBBItCgZsYXllcnMYCCADKAsyHS50dXJiby5yZXN1bHQudjEuTGF5ZXJSZWNlaXB0EhcKD3JlcXVlc3RlZF9zdGVwcxgJIAMoCRIWCg5leGVjdXRlZF9zdGVwcxgKIAMoCRIVCg1jb25maWdfZGlnZXN0GAsgASgMQgkKB19yZXN1bHQiQwoNRXhlY3V0aW9uSW5mbxIPCgdiYWNrZW5kGAEgASgJEg4KBmRldmljZRgCIAEoCRIRCglwcmVjaXNpb24YAyABKAki3gEKD01vZGVsUHJvdmVuYW5jZRIRCgltb2RlbF9yZWYYASABKAkSEQoJYW5ub3RhdG9yGAIgASgJEg8KB3ZlcnNpb24YAyABKAkSEwoLY29uZmlnX2hhc2gYBCABKAQSLgoGYnVuZGxlGAUgASgLMhkudHVyYm8ucmVzdWx0LnYxLk1vZGVsUmVmSACIAQESNgoJZXhlY3V0aW9uGAYgASgLMh4udHVyYm8ucmVzdWx0LnYxLkV4ZWN1dGlvbkluZm9IAYgBAUIJCgdfYnVuZGxlQgwKCl9leGVjdXRpb24iTgoORnJhZ21lbnRNZW1iZXISDQoFaW5kZXgYASABKA0SLQoHb3V0Y29tZRgCIAEoDjIcLnR1cmJvLnJlc3VsdC52MS5TcGFuT3V0Y29tZSKLAQoMU3BhbkZyYWdtZW50Eg0KBXN0YXJ0GAEgASgNEgsKA2VuZBgCIAEoDRItCgdvdXRjb21lGAMgASgOMhwudHVyYm8ucmVzdWx0LnYxLlNwYW5PdXRjb21lEjAKB21lbWJlcnMYBCADKAsyHy50dXJiby5yZXN1bHQudjEuRnJhZ21lbnRNZW1iZXIiQQoPTGF5ZXJJbmRleEJvdW5kEg0KBWxheWVyGAEgASgJEhAKCGluc3RhbmNlGAIgASgJEg0KBWJvdW5kGAMgASgNIq8EChNUeXBlZERvY3VtZW50UmVzdWx0Eg4KBmRvY19pZBgBIAEoCRIQCghyYXdfdGV4dBgCIAEoCRIMCgR2aWV3GAMgASgNEiwKB29mZnNldHMYBCABKA4yGy50dXJiby5yZXN1bHQudjEuT2Zmc2V0TW9kZRIwCgZtb2RlbHMYBSADKAsyIC50dXJiby5yZXN1bHQudjEuTW9kZWxQcm92ZW5hbmNlEigKBXZpZXdzGAYgAygLMhkudHVyYm8ucmVzdWx0LnYxLlZpZXdJbmZvEisKBmxheWVycxgHIAMoCzIbLnR1cmJvLnJlc3VsdC52MS5UeXBlZExheWVyEi0KBWlucHV0GAggASgLMh4udHVyYm8ucmVzdWx0LnYxLklucHV0SWRlbnRpdHkSLwoGcmVzdWx0GAkgASgLMh8udHVyYm8ucmVzdWx0LnYxLlJlc3VsdElkZW50aXR5EjQKCnByb3ZlbmFuY2UYCiADKAsyIC50dXJiby5yZXN1bHQudjEuTGF5ZXJQcm92ZW5hbmNlEjAKB21hcHBpbmcYCyABKAsyHy50dXJiby5yZXN1bHQudjEuTWFwcGluZ1BheWxvYWQSMwoHcmVjZWlwdBgMIAEoCzIiLnR1cmJvLnJlc3VsdC52MS5Qcm9jZXNzaW5nUmVjZWlwdBIeChF3aXRoaGVsZF90ZXh0X2xlbhgUIAEoDUgAiAEBQhQKEl93aXRoaGVsZF90ZXh0X2xlbiLMAwoKVHlwZWRMYXllchIKCgJpZBgBIAEoCRIQCghpbnN0YW5jZRgCIAEoCRIwCgZzdGF0dXMYAyABKA4yIC50dXJiby5yZXN1bHQudjEuTGF5ZXJXaXJlU3RhdHVzEioKBXNjb3BlGAUgASgOMhsudHVyYm8ucmVzdWx0LnYxLkFuY2hvcktpbmQSEgoKbW9kZWxfcmVmcxgGIAMoCRIZCgxhbmNob3JfbGF5ZXIYByABKAlIAIgBARI1Cgthbm5vdGF0aW9ucxgIIAMoCzIgLnR1cmJvLnJlc3VsdC52MS5UeXBlZEFubm90YXRpb24SNwoNaW5kZXhlc19sYXllchgJIAMoCzIgLnR1cmJvLnJlc3VsdC52MS5MYXllckluZGV4Qm91bmQSGAoLbmF0aXZlX3ZpZXcYCiABKA1IAYgBARIvCgVlcnJvchgLIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5MYXllckVycm9ySAKIAQESGAoQY3VzdG9tX3BpaV9raW5kcxgMIAMoCUIPCg1fYW5jaG9yX2xheWVyQg4KDF9uYXRpdmVfdmlld0IICgZfZXJyb3JKBAgEEAVSDXN0YXR1c19kZXRhaWwivwIKCkVudGl0eVZvdGUSEQoJYW5ub3RhdG9yGAEgASgJEhYKCW1vZGVsX3JlZhgCIAEoCUgAiAEBEiwKBXNwYW5zGAMgAygLMh0udHVyYm8ucmVzdWx0LnYxLlNwYW5GcmFnbWVudBIYCgtwcm9iYWJpbGl0eRgEIAEoAUgBiAEBEiMKFmNhbGlicmF0ZWRfcHJvYmFiaWxpdHkYBSABKAFIAogBARIXCgphYnN0ZW50aW9uGAYgASgJSAOIAQESEAoDaXJpGAcgASgJSASIAQESEwoGc2NoZW1lGAggASgJSAWIAQFCDAoKX21vZGVsX3JlZkIOCgxfcHJvYmFiaWxpdHlCGQoXX2NhbGlicmF0ZWRfcHJvYmFiaWxpdHlCDQoLX2Fic3RlbnRpb25CBgoEX2lyaUIJCgdfc2NoZW1lIjEKElNlbnRlbmNlQW5ub3RhdGlvbhINCgVpbmRleBgBIAEoDRIMCgR0ZXh0GAIgASgJIlIKD1Rva2VuQW5ub3RhdGlvbhIbCg5zZW50ZW5jZV9pbmRleBgBIAEoDUgAiAEBEg8KB3N1cmZhY2UYAiABKAlCEQoPX3NlbnRlbmNlX2luZGV4IocBCg5Xb3JkQW5ub3RhdGlvbhITCgt0b2tlbl9zdGFydBgBIAEoDRIRCgl0b2tlbl9lbmQYAiABKA0SMwoHc3Vic3BhbhgDIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnRIAIgBARIMCgRmb3JtGAQgASgJQgoKCF9zdWJzcGFuImAKEVN1YndvcmRBbm5vdGF0aW9uEhAKCHZvY2FiX2lkGAEgASgFEhgKC3Rva2VuX2luZGV4GAIgASgNSACIAQESDwoHc3VyZmFjZRgDIAEoCUIOCgxfdG9rZW5faW5kZXgiRQoQUG9zVGFnQW5ub3RhdGlvbhIOCgZ0YWdzZXQYASABKAkSCwoDdGFnGAIgASgJEhQKDHRhcmdldF9pbmRleBgDIAEoDSJBChdNb3JwaEZlYXR1cmVzQW5ub3RhdGlvbhIUCgx0YXJnZXRfaW5kZXgYASABKA0SEAoIZmVhdHVyZXMYAiABKAkiNgoPTGVtbWFBbm5vdGF0aW9uEhQKDHRhcmdldF9pbmRleBgBIAEoDRINCgVsZW1tYRgCIAEoCSIzCg5TdGVtQW5ub3RhdGlvbhITCgt0b2tlbl9pbmRleBgBIAEoDRIMCgRzdGVtGAIgASgJIoABCg5UZXJtQW5ub3RhdGlvbhITCgt0b2tlbl9pbmRleBgBIAEoDRIPCgdzdXJmYWNlGAIgASgJEg4KBmZvbGRlZBgDIAEoCRIRCgRzdGVtGAQgASgJSACIAQESEgoFbGVtbWEYBSABKAlIAYgBAUIHCgVfc3RlbUIICgZfbGVtbWEiRgoSQ2h1bmtUYWdBbm5vdGF0aW9uEg4KBnRhZ3NldBgBIAEoCRILCgN0YWcYAiABKAkSEwoLdG9rZW5faW5kZXgYAyABKA0iXQoVUGhyYXNlQ2h1bmtBbm5vdGF0aW9uEg4KBnRhZ3NldBgBIAEoCRIMCgRraW5kGAIgASgJEhMKC3Rva2VuX3N0YXJ0GAMgASgNEhEKCXRva2VuX2VuZBgEIAEoDSKYAQoQUGhyYXNlQW5ub3RhdGlvbhIOCgZ0YWdzZXQYASABKAkSDAoEa2luZBgCIAEoCRITCgt0b2tlbl9zdGFydBgDIAEoDRIRCgl0b2tlbl9lbmQYBCABKA0SEgoKaGVhZF90b2tlbhgFIAEoDRIZCgxwYXJlbnRfaW5kZXgYBiABKA1IAIgBAUIPCg1fcGFyZW50X2luZGV4InYKFERlcGVuZGVuY3lBbm5vdGF0aW9uEg4KBnRhZ3NldBgBIAEoCRIUCgx0YXJnZXRfaW5kZXgYAiABKA0SFwoKaGVhZF9pbmRleBgDIAEoDUgAiAEBEhAKCHJlbGF0aW9uGAQgASgJQg0KC19oZWFkX2luZGV4Iu8BChBFbnRpdHlBbm5vdGF0aW9uEg4KBnRhZ3NldBgBIAEoCRIMCgRraW5kGAIgASgJEhMKC3Rva2VuX3N0YXJ0GAMgASgNEhEKCXRva2VuX2VuZBgEIAEoDRIRCgljYW5vbmljYWwYBSABKAkSEgoFa2JfaWQYBiABKAlIAIgBARIqCgV2b3RlcxgHIAMoCzIbLnR1cmJvLnJlc3VsdC52MS5FbnRpdHlWb3RlEhAKA2lyaRgIIAEoCUgBiAEBEhMKBnNjaGVtZRgJIAEoCUgCiAEBQggKBl9rYl9pZEIGCgRfaXJpQgkKB19zY2hlbWUimwEKElJlbGF0aW9uQW5ub3RhdGlvbhIOCgZ0YWdzZXQYASABKAkSDAoEa2luZBgCIAEoCRIWCg5zdWJqZWN0X2VudGl0eRgDIAEoDRIVCg1vYmplY3RfZW50aXR5GAQgASgNEhAKA2lyaRgFIAEoCUgAiAEBEhMKBnNjaGVtZRgGIAEoCUgBiAEBQgYKBF9pcmlCCQoHX3NjaGVtZSL3AQoWQ29yZWZNZW50aW9uQW5ub3RhdGlvbhIWCg5zZW50ZW5jZV9pbmRleBgBIAEoDRITCgt0b2tlbl9zdGFydBgCIAEoDRIRCgl0b2tlbl9lbmQYAyABKA0SEgoKaGVhZF90b2tlbhgEIAEoDRIZCgxlbnRpdHlfaW5kZXgYBSABKA1IAIgBARIMCgRraW5kGAYgASgJEg4KBm9yaWdpbhgHIAEoCRIOCgZudW1iZXIYCCABKAkSDgoGZ2VuZGVyGAkgASgJEg8KB2FuaW1hY3kYCiABKAkSDgoGcGVyc29uGAsgASgJQg8KDV9lbnRpdHlfaW5kZXgiRwoUQ29yZWZDaGFpbkFubm90YXRpb24SFgoOcmVwcmVzZW50YXRpdmUYASABKAkSFwoPbWVudGlvbl9pbmRpY2VzGAIgAygNIiQKEVNwZWFrZXJBbm5vdGF0aW9uEg8KB3NwZWFrZXIYASABKAki9wEKFldvcmROZXRTZW5zZUFubm90YXRpb24SEwoLdG9rZW5faW5kZXgYASABKA0SFQoNc3luc2V0X29mZnNldBgCIAEoDRILCgNwb3MYAyABKAkSDwoHbGV4bmFtZRgEIAEoCRINCgVnbG9zcxgFIAEoCRIOCgZsZW1tYXMYBiADKAkSGAoQaHlwZXJueW1fb2Zmc2V0cxgHIAMoDRIRCglzeW5zZXRfaWQYCCABKAkSEAoIc2Vuc2VfaWQYCSABKAkSDQoFbGVtbWEYCiABKAkSEgoKc2Vuc2VfcmFuaxgLIAEoDRISCgpsZXhpY29uX2lkGAwgASgJIvoBChpMZXhpY2FsRXhwYW5zaW9uQW5ub3RhdGlvbhITCgt0b2tlbl9pbmRleBgBIAEoDRIQCghzeW5vbnltcxgCIAMoCRIRCgloeXBlcm55bXMYAyADKAkSEwoLZGVyaXZhdGlvbnMYBCADKAkSEwoLbW9ycGhfcm9vdHMYBSADKAkSDAoEdGVybRgGIAEoCRIQCghyZWxhdGlvbhgHIAEoDRINCgVkZXB0aBgIIAEoDRISCgpzZW5zZV9yYW5rGAkgASgNEg4KBndlaWdodBgKIAEoARIRCglzeW5zZXRfaWQYCyABKAkSEgoKbGV4aWNvbl9pZBgMIAEoCSKEAQoWR2xvc3NhcnlUZXJtQW5ub3RhdGlvbhIUCgxjYW5vbmljYWxfaWQYASABKAkSFwoPcHJlZmVycmVkX2xhYmVsGAIgASgJEhMKC2VudHJ5X2luZGV4GAMgASgNEhMKC3Rva2VuX3N0YXJ0GAQgASgNEhEKCXRva2VuX2VuZBgFIAEoDSLIAQoQTnVtYmVyQW5ub3RhdGlvbhIzCgxudW1lcmFsX3NwYW4YASABKAsyHS50dXJiby5yZXN1bHQudjEuU3BhbkZyYWdtZW50EhAKCG5lZ2F0aXZlGAIgASgIEhMKC2NvZWZmaWNpZW50GAMgASgJEg0KBXNjYWxlGAQgASgNEhIKCm11bHRpcGxpZXIYBSABKAkSDgoGbWFya2VyGAYgASgJEhAKCG5vdGF0aW9uGAcgASgJEhMKC3BsYWluX3ZhbHVlGAggASgJIjEKEU9yZGluYWxBbm5vdGF0aW9uEgwKBGJhc2UYASABKAkSDgoGb2Zmc2V0GAIgASgDIm8KD01vbmV5QW5ub3RhdGlvbhIQCghjdXJyZW5jeRgBIAEoCRIQCghuZWdhdGl2ZRgCIAEoCBITCgtjb2VmZmljaWVudBgDIAEoCRINCgVzY2FsZRgEIAEoBRIUCgxwbGFpbl9hbW91bnQYBSABKAkigQEKElF1YW50aXR5QW5ub3RhdGlvbhIMCgR1bml0GAEgASgJEhAKCG5lZ2F0aXZlGAIgASgIEhMKC2NvZWZmaWNpZW50GAMgASgJEg0KBXNjYWxlGAQgASgFEhMKC3BsYWluX3ZhbHVlGAUgASgJEhIKCmlzX3BlcmNlbnQYBiABKAgicQoSVGVtcG9yYWxBbm5vdGF0aW9uEhMKC2dyYW51bGFyaXR5GAEgASgJEg4KBm9yaWdpbhgCIAEoCRILCgNpc28YAyABKAkSDAoEeWVhchgEIAEoBRIOCgZwZXJpb2QYBSABKA0SCwoDZGF5GAYgASgNIsMBCg5UaW1lQW5ub3RhdGlvbhIMCgRraW5kGAEgASgJEg0KBWdyYWluGAIgASgJEhAKCG1vZGlmaWVyGAMgASgJEhIKBXN0YXJ0GAQgASgDSACIAQESEAoDZW5kGAUgASgDSAGIAQESGAoLZHVyYXRpb25fbXMYBiABKANIAogBARIRCglhbWJpZ3VvdXMYByABKAgSDQoFdGltZXgYCCABKAlCCAoGX3N0YXJ0QgYKBF9lbmRCDgoMX2R1cmF0aW9uX21zIk8KFkRvY3VtZW50RGF0ZUFubm90YXRpb24SDAoEeWVhchgBIAEoBRINCgVtb250aBgCIAEoDRILCgNkYXkYAyABKA0SCwoDaXNvGAQgASgJIu4BCg9QbGFjZVJlc29sdXRpb24SDgoGc291cmNlGAEgASgJEhEKCXJlY29yZF9pZBgCIAEoCRIWCg5jYW5vbmljYWxfbmFtZRgDIAEoCRIVCg1mZWF0dXJlX2NsYXNzGAQgASgJEhQKDGNvdW50cnlfY29kZRgFIAEoCRITCgthZG1pbjFfY29kZRgGIAEoCRITCgthZG1pbjJfY29kZRgHIAEoCRIQCghsYXRpdHVkZRgIIAEoARIRCglsb25naXR1ZGUYCSABKAESEgoKcG9wdWxhdGlvbhgKIAEoBBIQCgh0aW1lem9uZRgLIAEoCSI8ChJQbGFjZUFuY2VzdG9yUHJvdG8SCgoCaWQYASABKAkSDAoEbmFtZRgCIAEoCRIMCgRraW5kGAMgASgJIkoKEENvbnRhaW5tZW50Q2hhaW4SNgoJYW5jZXN0b3JzGAEgAygLMiMudHVyYm8ucmVzdWx0LnYxLlBsYWNlQW5jZXN0b3JQcm90byIxCgpSZWdpb25Wb3RlEhQKDGNvdW50cnlfY29kZRgBIAEoCRINCgVzaGFyZRgCIAEoASIxChJMYW5ndWFnZUFubm90YXRpb24SDAoEY29kZRgBIAEoCRINCgVzY29yZRgCIAEoASJKChZMYW5ndWFnZVNwYW5Bbm5vdGF0aW9uEgwKBGNvZGUYASABKAkSDgoGc2NyaXB0GAIgASgJEhIKCmNvbmZpZGVuY2UYAyABKAEiMgoSQ2F0ZWdvcnlTY29yZVByb3RvEg0KBWxhYmVsGAEgASgJEg0KBXNjb3JlGAIgASgBIpIBChJDYXRlZ29yeUFubm90YXRpb24SDgoGdGFnc2V0GAEgASgJEhIKCmJlc3RfbGFiZWwYAiABKAkSEQoJYWJzdGFpbmVkGAMgASgIEhAKCHNlbGVjdGVkGAQgAygJEjMKBnNjb3JlcxgFIAMoCzIjLnR1cmJvLnJlc3VsdC52MS5DYXRlZ29yeVNjb3JlUHJvdG8iXAoTU2VudGltZW50QW5ub3RhdGlvbhIQCghwb2xhcml0eRgBIAEoCRIQCghwb3NpdGl2ZRgCIAEoARIQCghuZWdhdGl2ZRgDIAEoARIPCgduZXV0cmFsGAQgASgBIkwKE0xhYmVsVG9rZW5TcGFuUHJvdG8SDQoFbGFiZWwYASABKAkSEwoLdG9rZW5fc3RhcnQYAiABKA0SEQoJdG9rZW5fZW5kGAMgASgNIoYBChFFbW90aW9uQW5ub3RhdGlvbhITCgt0YXJnZXRfa2luZBgBIAEoCRIUCgx0YXJnZXRfaW5kZXgYAiABKA0SDgoGc2NvcmVzGAMgAygBEjYKCGV2aWRlbmNlGAQgAygLMiQudHVyYm8ucmVzdWx0LnYxLkxhYmVsVG9rZW5TcGFuUHJvdG8ilgIKEEFzcGVjdEFubm90YXRpb24SGAoLdG9rZW5fc3RhcnQYASABKA1IAIgBARIWCgl0b2tlbl9lbmQYAiABKA1IAYgBARIbCg5zZW50ZW5jZV9pbmRleBgDIAEoDUgCiAEBEhUKCGNhdGVnb3J5GAQgASgJSAOIAQESEAoIcG9sYXJpdHkYBSABKAkSEAoIcG9zaXRpdmUYBiABKAESEAoIbmVnYXRpdmUYByABKAESDwoHbmV1dHJhbBgIIAEoARIXCg9vcGluaW9uX2luZGljZXMYCSADKA1CDgoMX3Rva2VuX3N0YXJ0QgwKCl90b2tlbl9lbmRCEQoPX3NlbnRlbmNlX2luZGV4QgsKCV9jYXRlZ29yeSJxChFPcGluaW9uQW5ub3RhdGlvbhITCgt0b2tlbl9zdGFydBgBIAEoDRIRCgl0b2tlbl9lbmQYAiABKA0SEAoIcG9sYXJpdHkYAyABKAESEQoJaW50ZW5zaXR5GAQgASgBEg8KB25lZ2F0ZWQYBSABKAgi8wEKFEluY2l2aWxpdHlBbm5vdGF0aW9uEhMKC3RhcmdldF9raW5kGAEgASgJEhQKDHRhcmdldF9pbmRleBgCIAEoDRIOCgZpbnN1bHQYAyABKAESEQoJcHJvZmFuaXR5GAQgASgBEg4KBnRocmVhdBgFIAEoARIXCg9pZGVudGl0eV9hdHRhY2sYBiABKAESEwoLaW50b2xlcmFuY2UYByABKAESFwoPc2V2ZXJlX3RveGljaXR5GAggASgBEjYKCGV2aWRlbmNlGAkgAygLMiQudHVyYm8ucmVzdWx0LnYxLkxhYmVsVG9rZW5TcGFuUHJvdG8ipQIKFFByYWdtYXRpY3NBbm5vdGF0aW9uEhYKDnNlbnRlbmNlX2luZGV4GAEgASgNEg0KBXNjb3JlGAIgASgBEiEKFHBvc2l0aXZlX3Rva2VuX3N0YXJ0GAMgASgNSACIAQESHwoScG9zaXRpdmVfdG9rZW5fZW5kGAQgASgNSAGIAQESIQoUbmVnYXRpdmVfdG9rZW5fc3RhcnQYBSABKA1IAogBARIfChJuZWdhdGl2ZV90b2tlbl9lbmQYBiABKA1IA4gBAUIXChVfcG9zaXRpdmVfdG9rZW5fc3RhcnRCFQoTX3Bvc2l0aXZlX3Rva2VuX2VuZEIXChVfbmVnYXRpdmVfdG9rZW5fc3RhcnRCFQoTX25lZ2F0aXZlX3Rva2VuX2VuZCJVCgpQaWlLaW5kUmVmEi0KB2J1aWx0aW4YASABKA4yGi50dXJiby5yZXN1bHQudjEuUGlpS2luZElkSAASEAoGY3VzdG9tGAIgASgNSABCBgoEa2luZCItCg5QaWlEZXRlY3RvclJlZhIKCgJpZBgBIAEoCRIPCgd2ZXJzaW9uGAIgASgJIhIKEFBpaVNoYXBlRXZpZGVuY2UiXwoTUGlpQ2hlY2tzdW1FdmlkZW5jZRI4CglhbGdvcml0aG0YASABKA4yJS50dXJiby5yZXN1bHQudjEuUGlpQ2hlY2tzdW1BbGdvcml0aG0SDgoGcGFzc2VkGAIgASgIIk8KEFBpaUxhYmVsRXZpZGVuY2USKwoEc3BhbhgBIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnQSDgoGcGhyYXNlGAIgASgNIjAKElBpaURlbnlIaXRFdmlkZW5jZRIMCgRsaXN0GAEgASgNEgwKBHRlcm0YAiABKA0iHwoPUGlpUnVsZUV2aWRlbmNlEgwKBHJ1bGUYASABKA0iogIKC1BpaUV2aWRlbmNlEjIKBXNoYXBlGAEgASgLMiEudHVyYm8ucmVzdWx0LnYxLlBpaVNoYXBlRXZpZGVuY2VIABI4CghjaGVja3N1bRgCIAEoCzIkLnR1cmJvLnJlc3VsdC52MS5QaWlDaGVja3N1bUV2aWRlbmNlSAASMgoFbGFiZWwYAyABKAsyIS50dXJiby5yZXN1bHQudjEuUGlpTGFiZWxFdmlkZW5jZUgAEjcKCGRlbnlfaGl0GAQgASgLMiMudHVyYm8ucmVzdWx0LnYxLlBpaURlbnlIaXRFdmlkZW5jZUgAEjAKBHJ1bGUYBSABKAsyIC50dXJiby5yZXN1bHQudjEuUGlpUnVsZUV2aWRlbmNlSABCBgoEZmFjdCKKAQoIUGlpU2NvcmUSDQoFdmFsdWUYASABKAISKwoEa2luZBgCIAEoDjIdLnR1cmJvLnJlc3VsdC52MS5QaWlTY29yZUtpbmQSLgoFbW9kZWwYAyABKAsyHy50dXJiby5yZXN1bHQudjEuUGlpRGV0ZWN0b3JSZWYSEgoKY2FsaWJyYXRlZBgEIAEoCCKAAwoKUGlpTWVudGlvbhIQCgRraW5kGAEgASgJQgIYARIbCg9jb25maWRlbmNlX3RpZXIYAiABKAlCAhgBEhYKCm5vcm1hbGl6ZWQYAyABKAlCAhgBEigKBXZhbHVlGAQgASgLMhkudHVyYm8ucmVzdWx0LnYxLlBpaVZhbHVlEjEKCGRldGVjdG9yGAUgASgLMh8udHVyYm8ucmVzdWx0LnYxLlBpaURldGVjdG9yUmVmEi4KCGV2aWRlbmNlGAYgAygLMhwudHVyYm8ucmVzdWx0LnYxLlBpaUV2aWRlbmNlEi0KBXNjb3JlGAcgASgLMhkudHVyYm8ucmVzdWx0LnYxLlBpaVNjb3JlSACIAQESLQoIa2luZF9yZWYYCiABKAsyGy50dXJiby5yZXN1bHQudjEuUGlpS2luZFJlZhI2Cgpjb25maWRlbmNlGAsgASgOMiIudHVyYm8ucmVzdWx0LnYxLlBpaUNvbmZpZGVuY2VUaWVyQggKBl9zY29yZSLGAQoIUGlpVmFsdWUSNQoId2l0aGhlbGQYASABKAsyIS50dXJiby5yZXN1bHQudjEuUGlpVmFsdWVXaXRoaGVsZEgAEi8KBXRva2VuGAIgASgLMh4udHVyYm8ucmVzdWx0LnYxLlBpaVZhbHVlVG9rZW5IABI5CgpjaXBoZXJ0ZXh0GAMgASgLMiMudHVyYm8ucmVzdWx0LnYxLlBpaVZhbHVlQ2lwaGVydGV4dEgAEg8KBWNsZWFyGAQgASgJSABCBgoEZm9ybSJGChBQaWlWYWx1ZVdpdGhoZWxkEjIKBnJlYXNvbhgBIAEoDjIiLnR1cmJvLnJlc3VsdC52MS5QaWlXaXRoaGVsZFJlYXNvbiJDCg1QaWlWYWx1ZVRva2VuEg0KBXRva2VuGAEgASgMEg4KBmtleV9pZBgCIAEoCRITCgtrZXlfdmVyc2lvbhgDIAEoDSJdChJQaWlWYWx1ZUNpcGhlcnRleHQSEgoKY2lwaGVydGV4dBgBIAEoDBIOCgZrZXlfaWQYAiABKAkSDgoGc2NoZW1lGAMgASgJEhMKC2tleV92ZXJzaW9uGAQgASgNInwKEFBpaU91dHB1dE9wdGlvbnMSFgoOcmV3cml0dGVuX3RleHQYASABKAgSEQoJZnVsbF90ZXh0GAIgASgIEg4KBmRldGFpbBgDIAEoCBItCgZ2YWx1ZXMYBCABKA4yHS50dXJiby5yZXN1bHQudjEuUGlpVmFsdWVGb3JtIk0KD1BpaUFsbG93UnVsZVJlZhIOCgR0ZXJtGAEgASgNSAASEQoHcGF0dGVybhgCIAEoDUgAEg8KBW93bmVyGAMgASgNSABCBgoEcnVsZSJxChBQaWlBbGxvd2VkQnlSdWxlEi0KBXNjb3BlGAEgASgOMh4udHVyYm8ucmVzdWx0LnYxLlBpaUFsbG93U2NvcGUSLgoEcnVsZRgCIAEoCzIgLnR1cmJvLnJlc3VsdC52MS5QaWlBbGxvd1J1bGVSZWYi0wEKDlBpaURpc3Bvc2l0aW9uEg4KBGtlcHQYASABKA1IABI8Cg9hbGxvd2VkX2J5X3J1bGUYAiABKAsyIS50dXJiby5yZXN1bHQudjEuUGlpQWxsb3dlZEJ5UnVsZUgAEhMKCW5lc3RlZF9pbhgDIAEoDUgAEjwKEHJlamVjdGVkX2J5X3J1bGUYBCABKA4yIC50dXJiby5yZXN1bHQudjEuUGlpUmVqZWN0UmVhc29uSAASEQoHcmVwZWF0cxgFIAEoDUgAQg0KC2Rpc3Bvc2l0aW9uIsoCChZQaWlDYW5kaWRhdGVBbm5vdGF0aW9uEikKBGtpbmQYASABKAsyGy50dXJiby5yZXN1bHQudjEuUGlpS2luZFJlZhIxCghkZXRlY3RvchgCIAEoCzIfLnR1cmJvLnJlc3VsdC52MS5QaWlEZXRlY3RvclJlZhIuCghldmlkZW5jZRgDIAMoCzIcLnR1cmJvLnJlc3VsdC52MS5QaWlFdmlkZW5jZRItCgVzY29yZRgEIAEoCzIZLnR1cmJvLnJlc3VsdC52MS5QaWlTY29yZUgAiAEBEjQKC2Rpc3Bvc2l0aW9uGAUgASgLMh8udHVyYm8ucmVzdWx0LnYxLlBpaURpc3Bvc2l0aW9uEjMKB3BsYW5uZWQYBiABKAsyIi50dXJiby5yZXN1bHQudjEuUGlpUGxhbm5lZFJld3JpdGVCCAoGX3Njb3JlIrABChFQaWlQbGFubmVkUmV3cml0ZRIqCgRydWxlGAEgASgLMhwudHVyYm8ucmVzdWx0LnYxLlBpaUVkaXRSdWxlEg8KB3J1bGVfaWQYAiABKAkSLgoIc3RyYXRlZ3kYAyABKA4yHC50dXJiby5yZXN1bHQudjEuUGlpU3RyYXRlZ3kSFwoPcG9saWN5X3JldmlzaW9uGAQgASgEEhUKDXBvbGljeV9kaWdlc3QYBSABKAwiWgoLUGlpRWRpdFJ1bGUSFgoMZGVmYXVsdF9ydWxlGAEgASgISAASKwoEa2luZBgCIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5QaWlLaW5kUmVmSABCBgoEcnVsZSLwAQoRUGlpRWRpdEFubm90YXRpb24SLQoGc291cmNlGAEgASgLMh0udHVyYm8ucmVzdWx0LnYxLlNwYW5GcmFnbWVudBIPCgdtZW1iZXJzGAIgAygNEioKBHJ1bGUYAyABKAsyHC50dXJiby5yZXN1bHQudjEuUGlpRWRpdFJ1bGUSLgoIc3RyYXRlZ3kYBCABKA4yHC50dXJiby5yZXN1bHQudjEuUGlpU3RyYXRlZ3kSFwoPcG9saWN5X3JldmlzaW9uGAUgASgEEg8KB3J1bGVfaWQYBiABKAkSFQoNcG9saWN5X2RpZ2VzdBgHIAEoDCLhAQoLUGlpUmlza0tpbmQSKQoEa2luZBgBIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5QaWlLaW5kUmVmEhAKCG1lbnRpb25zGAIgASgNEi4KCHNldmVyaXR5GAMgASgOMhwudHVyYm8ucmVzdWx0LnYxLlBpaVNldmVyaXR5EhYKDndlaWdodGVkX2NvdW50GAQgASgCEhQKDGNvbnRyaWJ1dGlvbhgFIAEoAhI3CglzdWdnZXN0ZWQYBiABKA4yJC50dXJiby5yZXN1bHQudjEuUGlpU3VnZ2VzdGVkUmV3cml0ZSLdAQoRUGlpUmlza0Fubm90YXRpb24SDQoFc2NvcmUYASABKAISLAoFbGV2ZWwYAiABKA4yHS50dXJiby5yZXN1bHQudjEuUGlpUmlza0xldmVsEhAKCG1lbnRpb25zGAMgASgNEh4KFmRlbnNpdHlfcGVyXzEwMDBfY2hhcnMYBCABKAISKwoFa2luZHMYBSADKAsyHC50dXJiby5yZXN1bHQudjEuUGlpUmlza0tpbmQSHQoVc2V2ZXJpdHlfdGFibGVfZGlnZXN0GAYgASgGEg0KBWNoYXJzGAcgASgNIiwKCU5vaXNlU3BhbhIQCghzZXZlcml0eRgBIAEoCRINCgVzY29yZRgCIAEoASIcCgxUZXh0QXJ0aWZhY3QSDAoEa2luZBgBIAEoCSLmAQoNRW1iZWRkZWRBc3NldBIOCgZmb3JtYXQYASABKAkSEgoKbWVkaWFfdHlwZRgCIAEoCRIVCg1kZWNsYXJlZF90eXBlGAMgASgJEhAKCGVuY29kaW5nGAQgASgJEjMKDHBheWxvYWRfc3BhbhgFIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnQSFQoNZGVjb2RlZF9ieXRlcxgGIAEoBBISCgV3aWR0aBgHIAEoDUgAiAEBEhMKBmhlaWdodBgIIAEoDUgBiAEBQggKBl93aWR0aEIJCgdfaGVpZ2h0Ij8KElNwZWxsaW5nQ29ycmVjdGlvbhISCgpzdWdnZXN0aW9uGAEgASgJEhUKDWVkaXRfZGlzdGFuY2UYAiABKA0iJQoVUGxhY2Vob2xkZXJBbm5vdGF0aW9uEgwKBGtpbmQYASABKAkiPQoPRW1vamlBbm5vdGF0aW9uEgwKBGtpbmQYASABKAkSDAoEbmFtZRgCIAEoCRIOCgZyZWdpb24YAyABKAkiKAoXUHJvdGVjdGVkU3BhbkFubm90YXRpb24SDQoFaW5kZXgYASABKA0iJgoWQWJicmV2aWF0aW9uQW5ub3RhdGlvbhIMCgRmb3JtGAEgASgJIlkKD01hdGNoQW5ub3RhdGlvbhITCgt0b2tlbl9zdGFydBgBIAEoDRIRCgl0b2tlbl9lbmQYAiABKA0SDQoFbGFiZWwYAyABKAkSDwoHcnVsZV9pZBgEIAEoDSJYChVCb2lsZXJwbGF0ZUFubm90YXRpb24SFAoMdGFyZ2V0X2luZGV4GAEgASgNEhEKBGtpbmQYAiABKAlIAIgBARINCgVzY29yZRgDIAEoAkIHCgVfa2luZCJAChRDb25maWRlbmNlQW5ub3RhdGlvbhIUCgx0YXJnZXRfaW5kZXgYASABKA0SEgoKY29uZmlkZW5jZRgCIAEoASJUChZTdG9wd29yZEZsYWdBbm5vdGF0aW9uEhMKC3Rva2VuX2luZGV4GAEgASgNEhAKCGxhbmd1YWdlGAIgASgJEhMKC2lzX3N0b3B3b3JkGAMgASgIIjcKEldvcmRUeXBlQW5ub3RhdGlvbhITCgt0b2tlbl9pbmRleBgBIAEoDRIMCgRraW5kGAIgASgJIpYBChFSZWFkaW5nQW5ub3RhdGlvbhITCgt0b2tlbl9pbmRleBgBIAEoDRIUCgdyZWFkaW5nGAIgASgJSACIAQESGgoNcHJvbnVuY2lhdGlvbhgDIAEoCUgBiAEBEhIKBWxlbW1hGAQgASgJSAKIAQFCCgoIX3JlYWRpbmdCEAoOX3Byb251bmNpYXRpb25CCAoGX2xlbW1hIlQKEUtleXdvcmRBbm5vdGF0aW9uEg4KBnBocmFzZRgBIAEoCRINCgVzY29yZRgCIAEoARIRCglhbGdvcml0aG0YAyABKAkSDQoFdGVybXMYBCABKA0iUgoYU291cmNlRW5jb2RpbmdBbm5vdGF0aW9uEhAKCGVuY29kaW5nGAEgASgJEhIKCmNvbmZpZGVuY2UYAiABKAISEAoIZXZpZGVuY2UYAyABKAkiVAoQVmVjdG9yQW5ub3RhdGlvbhIUCgx0YXJnZXRfaW5kZXgYASABKA0SCwoDZGltGAIgASgNEg0KBWVtcHR5GAMgASgIEg4KBnZhbHVlcxgEIAMoAiLcAgoPQ2h1bmtBbm5vdGF0aW9uEg0KBWxldmVsGAEgASgNEhkKDHBhcmVudF9pbmRleBgCIAEoDUgAiAEBEhYKDnNlbnRlbmNlX3N0YXJ0GAMgASgNEhQKDHNlbnRlbmNlX2VuZBgEIAEoDRISCgpjdXRfcmVhc29uGAUgASgJEgwKBGNvc3QYBiABKAMSFAoMbW9kZWxfdG9rZW5zGAcgASgNEhMKC292ZXJfYnVkZ2V0GAggASgIEhcKCnBhZ2Vfc3RhcnQYCSABKA1IAYgBARIVCghwYWdlX2VuZBgKIAEoDUgCiAEBEjkKCnBhZ2VfYm94ZXMYCyADKAsyJS50dXJiby5yZXN1bHQudjEuUGFnZUJvdW5kaW5nQm94UHJvdG8SDAoEdGV4dBgMIAEoCUIPCg1fcGFyZW50X2luZGV4Qg0KC19wYWdlX3N0YXJ0QgsKCV9wYWdlX2VuZCJfCg9MZXZlbEFubm90YXRpb24SDAoEa2luZBgBIAEoCRISCgp1bml0X2luZGV4GAIgASgNEhkKDHBhcmVudF9pbmRleBgDIAEoDUgAiAEBQg8KDV9wYXJlbnRfaW5kZXgiSgoSQm91bmRhcnlBbm5vdGF0aW9uEhYKDnNlbnRlbmNlX2luZGV4GAEgASgNEgwKBGNvc3QYAiABKAUSDgoGcmVhc29uGAMgASgJIl4KE1N0cnVjdHVyZUFubm90YXRpb24SDAoEa2luZBgBIAEoCRIZCgxwYXJlbnRfaW5kZXgYAiABKA1IAIgBARINCgVkZXB0aBgDIAEoDUIPCg1fcGFyZW50X2luZGV4InIKEEFuc3dlckFubm90YXRpb24SDQoFc2NvcmUYASABKAESEwoLcHJvYmFiaWxpdHkYAiABKAESEgoKbnVsbF9zY29yZRgDIAEoARIYChBudWxsX3Byb2JhYmlsaXR5GAQgASgBEgwKBHRleHQYBSABKAkiUwoORWRnZUFubm90YXRpb24SEgoKZnJvbV9pbmRleBgBIAEoDRIQCgh0b19pbmRleBgCIAEoDRIMCgRraW5kGAMgASgJEg0KBXNjb3JlGAQgASgBIiIKD0dyb3VwQW5ub3RhdGlvbhIPCgdtZW1iZXJzGAEgAygNIvEBChZMaW5rZWRFbnRpdHlBbm5vdGF0aW9uEhQKDGVudGl0eV9pbmRleBgBIAEoDRISCgVrYl9pZBgCIAEoCUgAiAEBEhMKC3Byb3ZpZGVyX2lkGAMgASgJEhYKDmNhbm9uaWNhbF9uYW1lGAQgASgJEhUKDW1hdGNoZWRfYWxpYXMYBSABKAkSDQoFc2NvcmUYBiABKAESFwoKbmlsX3JlYXNvbhgHIAEoCUgBiAEBEhgKC25pbF9jbHVzdGVyGAggASgNSAKIAQFCCAoGX2tiX2lkQg0KC19uaWxfcmVhc29uQg4KDF9uaWxfY2x1c3RlciKNAQoUQ2FsaWJyYXRlZEFubm90YXRpb24SFAoMdGFyZ2V0X2luZGV4GAEgASgNEgsKA3JhdxgCIAMoARISCgpjYWxpYnJhdGVkGAMgAygBEhYKDnByZWRpY3Rpb25fc2V0GAQgAygNEhcKCmFic3RlbnRpb24YBSABKAlIAIgBAUINCgtfYWJzdGVudGlvbiIzChtUb2tlblZlY3RvcldpbmRvd0Fubm90YXRpb24SFAoMd2luZG93X2luZGV4GAEgASgNIlgKE1V0ZjE2U3BhbkFubm90YXRpb24SFAoMdGFyZ2V0X2luZGV4GAEgASgNEg8KB3N0YXJ0MTYYAiABKA0SDQoFZW5kMTYYAyABKA0SCwoDY3V0GAQgASgIIpcBChJNb2RhbGl0eUFubm90YXRpb24SEAoIcG9sYXJpdHkYASABKAkSEQoJZXBpc3RlbWljGAIgASgJEg8KB2Rlb250aWMYAyABKAkSLwoDY3VlGAQgASgLMh0udHVyYm8ucmVzdWx0LnYxLlNwYW5GcmFnbWVudEgAiAEBEhIKCmNvbmZpZGVuY2UYBSABKAJCBgoEX2N1ZSKqAQoYQ29uc29saWRhdGVkTWVudGlvblByb3RvEisKBHNwYW4YASABKAsyHS50dXJiby5yZXN1bHQudjEuU3BhbkZyYWdtZW50EhkKDGVudGl0eV9pbmRleBgCIAEoDUgAiAEBEhkKEWlzX3JlcHJlc2VudGF0aXZlGAMgASgIEhEKBHJvbGUYBCABKAlIAYgBAUIPCg1fZW50aXR5X2luZGV4QgcKBV9yb2xlImQKE0VudGl0eVJlbGF0aW9uUHJvdG8SDwoHc3ViamVjdBgBIAEoDRIOCgZvYmplY3QYAiABKA0SDAoEa2luZBgDIAEoCRINCgVzY29yZRgEIAEoAhIPCgdzdXBwb3J0GAUgASgNIuwDChhEb2N1bWVudEVudGl0eUFubm90YXRpb24SFgoOY2Fub25pY2FsX25hbWUYASABKAkSDAoEa2luZBgCIAEoCRISCgVrYl9pZBgDIAEoCUgAiAEBEhUKCGxhdGl0dWRlGAQgASgCSAGIAQESFgoJbG9uZ2l0dWRlGAUgASgCSAKIAQESGQoMY291bnRyeV9jb2RlGAYgASgJSAOIAQESOwoIbWVudGlvbnMYByADKAsyKS50dXJiby5yZXN1bHQudjEuQ29uc29saWRhdGVkTWVudGlvblByb3RvEhUKDXN1YmplY3RfY291bnQYCCABKA0SFAoMb2JqZWN0X2NvdW50GAkgASgNEhYKDm1vZGlmaWVyX2NvdW50GAogASgNEhMKC290aGVyX2NvdW50GAsgASgNEhYKDm1lYW5fc2VudGltZW50GAwgASgCEhoKEnNlbnRpbWVudF9tZW50aW9ucxgNIAEoDRISCgpjb25maWRlbmNlGA4gASgCEjcKCXJlbGF0aW9ucxgPIAMoCzIkLnR1cmJvLnJlc3VsdC52MS5FbnRpdHlSZWxhdGlvblByb3RvQggKBl9rYl9pZEILCglfbGF0aXR1ZGVCDAoKX2xvbmdpdHVkZUIPCg1fY291bnRyeV9jb2RlIpcBChJFdmVudEFyZ3VtZW50UHJvdG8SKwoEc3BhbhgBIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnQSDAoEcm9sZRgCIAEoCRIWCg5hbmNob3JlZF9sYXllchgDIAEoCRIbCg5hbmNob3JlZF9pbmRleBgEIAEoDUgAiAEBQhEKD19hbmNob3JlZF9pbmRleCKjAQoPRXZlbnRBbm5vdGF0aW9uEhoKDXRyaWdnZXJfbGVtbWEYASABKAlIAIgBARIWCg5zZW50ZW5jZV9pbmRleBgCIAEoDRISCgpjb25maWRlbmNlGAMgASgCEjYKCWFyZ3VtZW50cxgEIAMoCzIjLnR1cmJvLnJlc3VsdC52MS5FdmVudEFyZ3VtZW50UHJvdG9CEAoOX3RyaWdnZXJfbGVtbWEiRAoNRWR1QW5ub3RhdGlvbhINCgVpbmRleBgBIAEoDRIWCg5zZW50ZW5jZV9pbmRleBgCIAEoDRIMCgR0ZXh0GAMgASgJIqYBChRTcGFyc2VUZXJtRW50cnlQcm90bxIPCgd0ZXJtX2lkGAEgASgNEg4KBndlaWdodBgCIAEoAhIwCgRzcGFuGAMgASgLMh0udHVyYm8ucmVzdWx0LnYxLlNwYW5GcmFnbWVudEgAiAEBEjIKC29jY3VycmVuY2VzGAQgAygLMh0udHVyYm8ucmVzdWx0LnYxLlNwYW5GcmFnbWVudEIHCgVfc3BhbiJlChVTcGFyc2VUZXJtc0Fubm90YXRpb24SFAoMdGFyZ2V0X2luZGV4GAEgASgNEjYKB2VudHJpZXMYAiADKAsyJS50dXJiby5yZXN1bHQudjEuU3BhcnNlVGVybUVudHJ5UHJvdG8ijwEKFUFsdGVybmF0aXZlQW5ub3RhdGlvbhIQCghwb3NpdGlvbhgBIAEoDRIXCg9wb3NpdGlvbl9sZW5ndGgYAiABKA0SEQoJbW9kZV9iaXRzGAMgASgNEhIKBXNjb3JlGAQgASgBSACIAQESEQoEZm9ybRgFIAEoCUgBiAEBQggKBl9zY29yZUIHCgVfZm9ybSJyChJUb2tlbkFyY0Fubm90YXRpb24SEAoIcG9zaXRpb24YASABKA0SFwoPcG9zaXRpb25fbGVuZ3RoGAIgASgNEgwKBHRlcm0YAyABKAkSDAoEa2luZBgEIAEoDRIVCg1udW1fcG9zaXRpb25zGAUgASgNInIKE05CZXN0Q2FuZGlkYXRlUHJvdG8SDAoEcmFuaxgBIAEoDRIWCg5zZXF1ZW5jZV9zY29yZRgCIAEoARILCgN0YWcYAyABKAkSGAoLcHJvYmFiaWxpdHkYBCABKAFIAIgBAUIOCgxfcHJvYmFiaWxpdHkicQoPTkJlc3RBbm5vdGF0aW9uEhQKDHRhcmdldF9pbmRleBgBIAEoDRIOCgZ0YWdzZXQYAiABKAkSOAoKY2FuZGlkYXRlcxgDIAMoCzIkLnR1cmJvLnJlc3VsdC52MS5OQmVzdENhbmRpZGF0ZVByb3RvIpMBChNUYWJsZUNlbGxBbm5vdGF0aW9uEhAKCHRhYmxlX2lkGAEgASgNEhEKCXJvd19pbmRleBgCIAEoDRIRCgljb2xfaW5kZXgYAyABKA0SEAoIcm93X3NwYW4YBCABKA0SEAoIY29sX3NwYW4YBSABKA0SEQoJaXNfaGVhZGVyGAYgASgIEg0KBWFsaWduGAcgASgJItkBChZLZXlWYWx1ZVBhaXJBbm5vdGF0aW9uEi8KCGtleV9zcGFuGAEgASgLMh0udHVyYm8ucmVzdWx0LnYxLlNwYW5GcmFnbWVudBI1Cg5zZXBhcmF0b3Jfc3BhbhgCIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnQSMQoKdmFsdWVfc3BhbhgDIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnQSEAoIa2V5X3RleHQYBCABKAkSEgoKdmFsdWVfdGV4dBgFIAEoCSKxAQoYRW50aXR5U2FsaWVuY2VBbm5vdGF0aW9uEhQKDGVudGl0eV9pbmRleBgBIAEoDRIQCghzYWxpZW5jZRgCIAEoAhIMCgRyYW5rGAMgASgNEhYKDnBvc2l0aW9uX3Njb3JlGAQgASgCEhQKDHN5bnRheF9zY29yZRgFIAEoAhIXCg9mcmVxdWVuY3lfc2NvcmUYBiABKAISGAoQY2VudHJhbGl0eV9zY29yZRgHIAEoAiKoAQoaQ2h1bmtUYWJsZUhlYWRlckFubm90YXRpb24SEwoLY2h1bmtfaW5kZXgYASABKA0SEAoIdGFibGVfaWQYAiABKA0SFwoPaXNfY29udGludWF0aW9uGAMgASgIEjMKDGhlYWRlcl9jZWxscxgEIAMoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnQSFQoNaGVhZGVyX3ByZWZpeBgFIAEoCSKAAQoVUmVjb3JkVmFsdWVBbm5vdGF0aW9uEhQKDHJlY29yZF9pbmRleBgBIAEoDRITCgtyZWNvcmRfdHlwZRgCIAEoCRIQCghpbnN0YW5jZRgDIAEoDRIMCgRwYXRoGAQgASgJEg0KBXNjb3JlGAUgASgBEg0KBWxvZ2l0GAYgASgBIv0EChhRdWFsaXR5TWV0cmljc0Fubm90YXRpb24SHAoPY29tcG9zaXRlX3Njb3JlGAEgASgCSACIAQESIwoWbXRsZF9sZXhpY2FsX2RpdmVyc2l0eRgCIAEoAkgBiAEBEiEKFGZsZXNjaF9raW5jYWlkX2dyYWRlGAMgASgCSAKIAQESKAobYXV0b21hdGVkX3JlYWRhYmlsaXR5X2luZGV4GAQgASgCSAOIAQESHwoSY29sZW1hbl9saWF1X2luZGV4GAUgASgCSASIAQESIAoTaW5mb3JtYXRpb25fZGVuc2l0eRgGIAEoAkgFiAEBEhgKC2FscGhhX3JhdGlvGAcgASgCSAaIAQESGAoLZGlnaXRfcmF0aW8YCCABKAJIB4gBARIZCgxzeW1ib2xfcmF0aW8YCSABKAJICIgBARIdChB3aGl0ZXNwYWNlX3JhdGlvGAogASgCSAmIAQESHgoRcmVwbGFjZW1lbnRfcmF0aW8YCyABKAJICogBARINCgVmbGFncxgMIAEoDUISChBfY29tcG9zaXRlX3Njb3JlQhkKF19tdGxkX2xleGljYWxfZGl2ZXJzaXR5QhcKFV9mbGVzY2hfa2luY2FpZF9ncmFkZUIeChxfYXV0b21hdGVkX3JlYWRhYmlsaXR5X2luZGV4QhUKE19jb2xlbWFuX2xpYXVfaW5kZXhCFgoUX2luZm9ybWF0aW9uX2RlbnNpdHlCDgoMX2FscGhhX3JhdGlvQg4KDF9kaWdpdF9yYXRpb0IPCg1fc3ltYm9sX3JhdGlvQhMKEV93aGl0ZXNwYWNlX3JhdGlvQhQKEl9yZXBsYWNlbWVudF9yYXRpbyL9AgobR3JhbW1hckRpYWdub3N0aWNBbm5vdGF0aW9uEg8KB3J1bGVfaWQYASABKAkSTAoIY2F0ZWdvcnkYAiABKA4yNS50dXJiby5yZXN1bHQudjEuR3JhbW1hckRpYWdub3N0aWNBbm5vdGF0aW9uLkNhdGVnb3J5SACIAQESDwoHbWVzc2FnZRgDIAEoCRIUCgxyZXBsYWNlbWVudHMYBCADKAkSEgoKY29uZmlkZW5jZRgFIAEoAiK2AQoIQ2F0ZWdvcnkSGgoWU1VCSkVDVF9WRVJCX0FHUkVFTUVOVBAAEh0KGURFVEVSTUlORVJfTk9VTl9BR1JFRU1FTlQQARIVChFBUlRJQ0xFX1BIT05FVElDUxACEhcKE0FVWElMSUFSWV9WRVJCX0ZPUk0QAxISCg5SRVBFQVRFRF9UT0tFThAEEhMKD0NBU0VfR09WRVJOTUVOVBAFEhYKEkNMQVVTRV9QVU5DVFVBVElPThAGQgsKCV9jYXRlZ29yeSJOCg9FdmlkZW5jZVN1cHBvcnQSDQoFbGF5ZXIYASABKAkSEAoIaW5zdGFuY2UYAiABKAkSDQoFc3RhcnQYAyABKA0SCwoDZW5kGAQgASgNIqUCChJFdmlkZW5jZUFubm90YXRpb24SFAoMdGFyZ2V0X2luZGV4GAEgASgNEhYKCXJhd19zY29yZRgCIAEoAUgAiAEBEiMKFmNhbGlicmF0ZWRfcHJvYmFiaWxpdHkYAyABKAFIAYgBARIXCgphYnN0ZW50aW9uGAQgASgJSAKIAQESMQoHc3VwcG9ydBgFIAMoCzIgLnR1cmJvLnJlc3VsdC52MS5FdmlkZW5jZVN1cHBvcnQSEAoDaXJpGAYgASgJSAOIAQESEwoGc2NoZW1lGAcgASgJSASIAQFCDAoKX3Jhd19zY29yZUIZChdfY2FsaWJyYXRlZF9wcm9iYWJpbGl0eUINCgtfYWJzdGVudGlvbkIGCgRfaXJpQgkKB19zY2hlbWUiwAIKE1F1b3RhdGlvbkFubm90YXRpb24SPAoEa2luZBgBIAEoDjIpLnR1cmJvLnJlc3VsdC52MS5RdW90YXRpb25Bbm5vdGF0aW9uLktpbmRIAIgBARIXCgpjb25maWRlbmNlGAIgASgCSAGIAQESLgoHc3BlYWtlchgDIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnQSLwoIY3VlX3ZlcmIYBCABKAsyHS50dXJiby5yZXN1bHQudjEuU3BhbkZyYWdtZW50EhoKDXNwZWFrZXJfY2hhaW4YBSABKA1IAogBASIrCgRLaW5kEgoKBkRJUkVDVBAAEgwKCElORElSRUNUEAESCQoFTUlYRUQQAkIHCgVfa2luZEINCgtfY29uZmlkZW5jZUIQCg5fc3BlYWtlcl9jaGFpbiJUChRQYWdlQm91bmRpbmdCb3hQcm90bxIMCgRwYWdlGAEgASgNEgoKAngwGAIgASgCEgoKAnkwGAMgASgCEgoKAngxGAQgASgCEgoKAnkxGAUgASgCIlMKE0xheW91dEJveEFubm90YXRpb24SDAoEcGFnZRgBIAEoDRIKCgJ4MBgCIAEoAhIKCgJ5MBgDIAEoAhIKCgJ4MRgEIAEoAhIKCgJ5MRgFIAEoAiK1AQoXQ2h1bmtDaXRhdGlvbkFubm90YXRpb24SEwoLY2h1bmtfaW5kZXgYASABKA0SFwoKcGFnZV9zdGFydBgCIAEoDUgAiAEBEhUKCHBhZ2VfZW5kGAMgASgNSAGIAQESOQoKcGFnZV9ib3hlcxgEIAMoCzIlLnR1cmJvLnJlc3VsdC52MS5QYWdlQm91bmRpbmdCb3hQcm90b0INCgtfcGFnZV9zdGFydEILCglfcGFnZV9lbmQiqCsKD1R5cGVkQW5ub3RhdGlvbhIsCgVzcGFucxgBIAMoCzIdLnR1cmJvLnJlc3VsdC52MS5TcGFuRnJhZ21lbnQSGAoLcHJvYmFiaWxpdHkYAiABKAFIAYgBARIWCgltb2RlbF9yZWYYAyABKAlIAogBARI3CghzZW50ZW5jZRgKIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5TZW50ZW5jZUFubm90YXRpb25IABIxCgV0b2tlbhgLIAEoCzIgLnR1cmJvLnJlc3VsdC52MS5Ub2tlbkFubm90YXRpb25IABIvCgR3b3JkGAwgASgLMh8udHVyYm8ucmVzdWx0LnYxLldvcmRBbm5vdGF0aW9uSAASNQoHc3Vid29yZBgNIAEoCzIiLnR1cmJvLnJlc3VsdC52MS5TdWJ3b3JkQW5ub3RhdGlvbkgAEjQKB3Bvc190YWcYDiABKAsyIS50dXJiby5yZXN1bHQudjEuUG9zVGFnQW5ub3RhdGlvbkgAEkIKDm1vcnBoX2ZlYXR1cmVzGA8gASgLMigudHVyYm8ucmVzdWx0LnYxLk1vcnBoRmVhdHVyZXNBbm5vdGF0aW9uSAASMQoFbGVtbWEYECABKAsyIC50dXJiby5yZXN1bHQudjEuTGVtbWFBbm5vdGF0aW9uSAASLwoEc3RlbRgRIAEoCzIfLnR1cmJvLnJlc3VsdC52MS5TdGVtQW5ub3RhdGlvbkgAEi8KBHRlcm0YEiABKAsyHy50dXJiby5yZXN1bHQudjEuVGVybUFubm90YXRpb25IABI4CgljaHVua190YWcYEyABKAsyIy50dXJiby5yZXN1bHQudjEuQ2h1bmtUYWdBbm5vdGF0aW9uSAASPgoMcGhyYXNlX2NodW5rGBQgASgLMiYudHVyYm8ucmVzdWx0LnYxLlBocmFzZUNodW5rQW5ub3RhdGlvbkgAEjMKBnBocmFzZRgVIAEoCzIhLnR1cmJvLnJlc3VsdC52MS5QaHJhc2VBbm5vdGF0aW9uSAASOwoKZGVwZW5kZW5jeRgWIAEoCzIlLnR1cmJvLnJlc3VsdC52MS5EZXBlbmRlbmN5QW5ub3RhdGlvbkgAEjMKBmVudGl0eRgXIAEoCzIhLnR1cmJvLnJlc3VsdC52MS5FbnRpdHlBbm5vdGF0aW9uSAASNwoIcmVsYXRpb24YGCABKAsyIy50dXJiby5yZXN1bHQudjEuUmVsYXRpb25Bbm5vdGF0aW9uSAASQAoNY29yZWZfbWVudGlvbhgZIAEoCzInLnR1cmJvLnJlc3VsdC52MS5Db3JlZk1lbnRpb25Bbm5vdGF0aW9uSAASPAoLY29yZWZfY2hhaW4YGiABKAsyJS50dXJiby5yZXN1bHQudjEuQ29yZWZDaGFpbkFubm90YXRpb25IABI1CgdzcGVha2VyGBsgASgLMiIudHVyYm8ucmVzdWx0LnYxLlNwZWFrZXJBbm5vdGF0aW9uSAASQAoNd29yZG5ldF9zZW5zZRgcIAEoCzInLnR1cmJvLnJlc3VsdC52MS5Xb3JkTmV0U2Vuc2VBbm5vdGF0aW9uSAASSAoRbGV4aWNhbF9leHBhbnNpb24YHSABKAsyKy50dXJiby5yZXN1bHQudjEuTGV4aWNhbEV4cGFuc2lvbkFubm90YXRpb25IABJACg1nbG9zc2FyeV90ZXJtGB4gASgLMicudHVyYm8ucmVzdWx0LnYxLkdsb3NzYXJ5VGVybUFubm90YXRpb25IABIzCgZudW1iZXIYHyABKAsyIS50dXJiby5yZXN1bHQudjEuTnVtYmVyQW5ub3RhdGlvbkgAEjUKB29yZGluYWwYICABKAsyIi50dXJiby5yZXN1bHQudjEuT3JkaW5hbEFubm90YXRpb25IABIxCgVtb25leRghIAEoCzIgLnR1cmJvLnJlc3VsdC52MS5Nb25leUFubm90YXRpb25IABI3CghxdWFudGl0eRgiIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5RdWFudGl0eUFubm90YXRpb25IABI3Cgh0ZW1wb3JhbBgjIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5UZW1wb3JhbEFubm90YXRpb25IABIvCgR0aW1lGCQgASgLMh8udHVyYm8ucmVzdWx0LnYxLlRpbWVBbm5vdGF0aW9uSAASQAoNZG9jdW1lbnRfZGF0ZRglIAEoCzInLnR1cmJvLnJlc3VsdC52MS5Eb2N1bWVudERhdGVBbm5vdGF0aW9uSAASMQoFcGxhY2UYJiABKAsyIC50dXJiby5yZXN1bHQudjEuUGxhY2VSZXNvbHV0aW9uSAASOAoLY29udGFpbm1lbnQYJyABKAsyIS50dXJiby5yZXN1bHQudjEuQ29udGFpbm1lbnRDaGFpbkgAEjIKC3JlZ2lvbl92b3RlGCggASgLMhsudHVyYm8ucmVzdWx0LnYxLlJlZ2lvblZvdGVIABI3CghsYW5ndWFnZRgpIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5MYW5ndWFnZUFubm90YXRpb25IABJACg1sYW5ndWFnZV9zcGFuGCogASgLMicudHVyYm8ucmVzdWx0LnYxLkxhbmd1YWdlU3BhbkFubm90YXRpb25IABI3CghjYXRlZ29yeRgrIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5DYXRlZ29yeUFubm90YXRpb25IABI5CglzZW50aW1lbnQYLCABKAsyJC50dXJiby5yZXN1bHQudjEuU2VudGltZW50QW5ub3RhdGlvbkgAEjUKB2Vtb3Rpb24YLSABKAsyIi50dXJiby5yZXN1bHQudjEuRW1vdGlvbkFubm90YXRpb25IABIzCgZhc3BlY3QYLiABKAsyIS50dXJiby5yZXN1bHQudjEuQXNwZWN0QW5ub3RhdGlvbkgAEjUKB29waW5pb24YLyABKAsyIi50dXJiby5yZXN1bHQudjEuT3BpbmlvbkFubm90YXRpb25IABI7CgppbmNpdmlsaXR5GDAgASgLMiUudHVyYm8ucmVzdWx0LnYxLkluY2l2aWxpdHlBbm5vdGF0aW9uSAASOwoKcHJhZ21hdGljcxgxIAEoCzIlLnR1cmJvLnJlc3VsdC52MS5QcmFnbWF0aWNzQW5ub3RhdGlvbkgAEioKA3BpaRgyIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5QaWlNZW50aW9uSAASKwoFbm9pc2UYMyABKAsyGi50dXJiby5yZXN1bHQudjEuTm9pc2VTcGFuSAASMQoIYXJ0aWZhY3QYNCABKAsyHS50dXJiby5yZXN1bHQudjEuVGV4dEFydGlmYWN0SAASLwoFYXNzZXQYNSABKAsyHi50dXJiby5yZXN1bHQudjEuRW1iZWRkZWRBc3NldEgAEjkKCmNvcnJlY3Rpb24YNiABKAsyIy50dXJiby5yZXN1bHQudjEuU3BlbGxpbmdDb3JyZWN0aW9uSAASPQoLcGxhY2Vob2xkZXIYNyABKAsyJi50dXJiby5yZXN1bHQudjEuUGxhY2Vob2xkZXJBbm5vdGF0aW9uSAASMQoFZW1vamkYOCABKAsyIC50dXJiby5yZXN1bHQudjEuRW1vamlBbm5vdGF0aW9uSAASQgoOcHJvdGVjdGVkX3NwYW4YOSABKAsyKC50dXJiby5yZXN1bHQudjEuUHJvdGVjdGVkU3BhbkFubm90YXRpb25IABI/CgxhYmJyZXZpYXRpb24YOiABKAsyJy50dXJiby5yZXN1bHQudjEuQWJicmV2aWF0aW9uQW5ub3RhdGlvbkgAEjYKCnJ1bGVfbWF0Y2gYOyABKAsyIC50dXJiby5yZXN1bHQudjEuTWF0Y2hBbm5vdGF0aW9uSAASPQoLYm9pbGVycGxhdGUYPCABKAsyJi50dXJiby5yZXN1bHQudjEuQm9pbGVycGxhdGVBbm5vdGF0aW9uSAASOwoKY29uZmlkZW5jZRg9IAEoCzIlLnR1cmJvLnJlc3VsdC52MS5Db25maWRlbmNlQW5ub3RhdGlvbkgAEkAKDXN0b3B3b3JkX2ZsYWcYPiABKAsyJy50dXJiby5yZXN1bHQudjEuU3RvcHdvcmRGbGFnQW5ub3RhdGlvbkgAEjgKCXdvcmRfdHlwZRg/IAEoCzIjLnR1cmJvLnJlc3VsdC52MS5Xb3JkVHlwZUFubm90YXRpb25IABI1CgdyZWFkaW5nGEAgASgLMiIudHVyYm8ucmVzdWx0LnYxLlJlYWRpbmdBbm5vdGF0aW9uSAASNQoHa2V5d29yZBhBIAEoCzIiLnR1cmJvLnJlc3VsdC52MS5LZXl3b3JkQW5ub3RhdGlvbkgAEkQKD3NvdXJjZV9lbmNvZGluZxhCIAEoCzIpLnR1cmJvLnJlc3VsdC52MS5Tb3VyY2VFbmNvZGluZ0Fubm90YXRpb25IABIzCgZ2ZWN0b3IYQyABKAsyIS50dXJiby5yZXN1bHQudjEuVmVjdG9yQW5ub3RhdGlvbkgAEjEKBWNodW5rGEQgASgLMiAudHVyYm8ucmVzdWx0LnYxLkNodW5rQW5ub3RhdGlvbkgAEjYKCmxldmVsX3VuaXQYRSABKAsyIC50dXJiby5yZXN1bHQudjEuTGV2ZWxBbm5vdGF0aW9uSAASNwoIYm91bmRhcnkYRiABKAsyIy50dXJiby5yZXN1bHQudjEuQm91bmRhcnlBbm5vdGF0aW9uSAASOQoJc3RydWN0dXJlGEcgASgLMiQudHVyYm8ucmVzdWx0LnYxLlN0cnVjdHVyZUFubm90YXRpb25IABIzCgZhbnN3ZXIYSCABKAsyIS50dXJiby5yZXN1bHQudjEuQW5zd2VyQW5ub3RhdGlvbkgAEi8KBGVkZ2UYSSABKAsyHy50dXJiby5yZXN1bHQudjEuRWRnZUFubm90YXRpb25IABIxCgVncm91cBhKIAEoCzIgLnR1cmJvLnJlc3VsdC52MS5Hcm91cEFubm90YXRpb25IABJACg1saW5rZWRfZW50aXR5GEsgASgLMicudHVyYm8ucmVzdWx0LnYxLkxpbmtlZEVudGl0eUFubm90YXRpb25IABI7CgpjYWxpYnJhdGVkGEwgASgLMiUudHVyYm8ucmVzdWx0LnYxLkNhbGlicmF0ZWRBbm5vdGF0aW9uSAASSwoTdG9rZW5fdmVjdG9yX3dpbmRvdxhNIAEoCzIsLnR1cmJvLnJlc3VsdC52MS5Ub2tlblZlY3RvcldpbmRvd0Fubm90YXRpb25IABI6Cgp1dGYxNl9zcGFuGE4gASgLMiQudHVyYm8ucmVzdWx0LnYxLlV0ZjE2U3BhbkFubm90YXRpb25IABI3Cghtb2RhbGl0eRhPIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5Nb2RhbGl0eUFubm90YXRpb25IABJECg9kb2N1bWVudF9lbnRpdHkYUCABKAsyKS50dXJiby5yZXN1bHQudjEuRG9jdW1lbnRFbnRpdHlBbm5vdGF0aW9uSAASMQoFZXZlbnQYUSABKAsyIC50dXJiby5yZXN1bHQudjEuRXZlbnRBbm5vdGF0aW9uSAASLQoDZWR1GFIgASgLMh4udHVyYm8ucmVzdWx0LnYxLkVkdUFubm90YXRpb25IABI+CgxzcGFyc2VfdGVybXMYUyABKAsyJi50dXJiby5yZXN1bHQudjEuU3BhcnNlVGVybXNBbm5vdGF0aW9uSAASPQoLYWx0ZXJuYXRpdmUYVCABKAsyJi50dXJiby5yZXN1bHQudjEuQWx0ZXJuYXRpdmVBbm5vdGF0aW9uSAASMQoFbmJlc3QYVSABKAsyIC50dXJiby5yZXN1bHQudjEuTkJlc3RBbm5vdGF0aW9uSAASOgoKdGFibGVfY2VsbBhWIAEoCzIkLnR1cmJvLnJlc3VsdC52MS5UYWJsZUNlbGxBbm5vdGF0aW9uSAASQQoOa2V5X3ZhbHVlX3BhaXIYVyABKAsyJy50dXJiby5yZXN1bHQudjEuS2V5VmFsdWVQYWlyQW5ub3RhdGlvbkgAEj4KDHJlY29yZF92YWx1ZRhYIAEoCzImLnR1cmJvLnJlc3VsdC52MS5SZWNvcmRWYWx1ZUFubm90YXRpb25IABJECg9lbnRpdHlfc2FsaWVuY2UYWSABKAsyKS50dXJiby5yZXN1bHQudjEuRW50aXR5U2FsaWVuY2VBbm5vdGF0aW9uSAASSQoSY2h1bmtfdGFibGVfaGVhZGVyGFogASgLMisudHVyYm8ucmVzdWx0LnYxLkNodW5rVGFibGVIZWFkZXJBbm5vdGF0aW9uSAASQQoMdGV4dF9xdWFsaXR5GFsgASgLMikudHVyYm8ucmVzdWx0LnYxLlF1YWxpdHlNZXRyaWNzQW5ub3RhdGlvbkgAEkEKDHNwYW5fcXVhbGl0eRhcIAEoCzIpLnR1cmJvLnJlc3VsdC52MS5RdWFsaXR5TWV0cmljc0Fubm90YXRpb25IABI3CghldmlkZW5jZRhdIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5FdmlkZW5jZUFubm90YXRpb25IABI5CglxdW90YXRpb24YXiABKAsyJC50dXJiby5yZXN1bHQudjEuUXVvdGF0aW9uQW5ub3RhdGlvbkgAEjoKCmxheW91dF9ib3gYXyABKAsyJC50dXJiby5yZXN1bHQudjEuTGF5b3V0Qm94QW5ub3RhdGlvbkgAEkIKDmNodW5rX2NpdGF0aW9uGGAgASgLMigudHVyYm8ucmVzdWx0LnYxLkNodW5rQ2l0YXRpb25Bbm5vdGF0aW9uSAASSgoSZ3JhbW1hcl9kaWFnbm9zdGljGGEgASgLMiwudHVyYm8ucmVzdWx0LnYxLkdyYW1tYXJEaWFnbm9zdGljQW5ub3RhdGlvbkgAEjYKCHBpaV9lZGl0GGIgASgLMiIudHVyYm8ucmVzdWx0LnYxLlBpaUVkaXRBbm5vdGF0aW9uSAASQAoNcGlpX2NhbmRpZGF0ZRhjIAEoCzInLnR1cmJvLnJlc3VsdC52MS5QaWlDYW5kaWRhdGVBbm5vdGF0aW9uSAASNgoIcGlpX3Jpc2sYZCABKAsyIi50dXJiby5yZXN1bHQudjEuUGlpUmlza0Fubm90YXRpb25IABI4Cgl0b2tlbl9hcmMYZSABKAsyIy50dXJiby5yZXN1bHQudjEuVG9rZW5BcmNBbm5vdGF0aW9uSABCBwoFdmFsdWVCDgoMX3Byb2JhYmlsaXR5QgwKCl9tb2RlbF9yZWYqVQoKT2Zmc2V0TW9kZRIUChBPRkZTRVRfTU9ERV9VVEY4EAASFQoRT0ZGU0VUX01PREVfVVRGMTYQARIaChZPRkZTRVRfTU9ERV9DT0RFX1BPSU5UEAIqiwEKD0xheWVyV2lyZVN0YXR1cxIhCh1MQVlFUl9XSVJFX1NUQVRVU19VTlNQRUNJRklFRBAAEhgKFExBWUVSX1dJUkVfU1RBVFVTX09LEAESHQoZTEFZRVJfV0lSRV9TVEFUVVNfU0tJUFBFRBACEhwKGExBWUVSX1dJUkVfU1RBVFVTX0ZBSUxFRBADKvcDCg5MYXllckVycm9yS2luZBIgChxMQVlFUl9FUlJPUl9LSU5EX1VOU1BFQ0lGSUVEEAASHQoZTEFZRVJfRVJST1JfS0lORF9ERUNMSU5FRBABEh0KGUxBWUVSX0VSUk9SX0tJTkRfVVBTVFJFQU0QAhIcChhMQVlFUl9FUlJPUl9LSU5EX01JU1NJTkcQAxIeChpMQVlFUl9FUlJPUl9LSU5EX0RVUExJQ0FURRAEEhoKFkxBWUVSX0VSUk9SX0tJTkRfQ0xBU0gQBRIbChdMQVlFUl9FUlJPUl9LSU5EX0JPVU5EUxAGEh8KG0xBWUVSX0VSUk9SX0tJTkRfTUlTQUxJR05FRBAHEh4KGkxBWUVSX0VSUk9SX0tJTkRfVU5BTElHTkVEEAgSHAoYTEFZRVJfRVJST1JfS0lORF9JTlZBTElEEAkSHQoZTEFZRVJfRVJST1JfS0lORF9QSVBFTElORRAKEh4KGkxBWUVSX0VSUk9SX0tJTkRfQU5OT1RBVE9SEAsSGgoWTEFZRVJfRVJST1JfS0lORF9QQU5JQxAMEhsKF0xBWUVSX0VSUk9SX0tJTkRfT0ZGU0VUEA0SGwoXTEFZRVJfRVJST1JfS0lORF9TT1VSQ0UQDhIaChZMQVlFUl9FUlJPUl9LSU5EX0xJTUlUEA8q1wEKEFByb2Nlc3NpbmdTdGF0dXMSIQodUFJPQ0VTU0lOR19TVEFUVVNfVU5TUEVDSUZJRUQQABIeChpQUk9DRVNTSU5HX1NUQVRVU19DT01QTEVURRABEh0KGVBST0NFU1NJTkdfU1RBVFVTX1BBUlRJQUwQAhIiCh5QUk9DRVNTSU5HX1NUQVRVU19OT1RfQVNTRVNTRUQQAxIcChhQUk9DRVNTSU5HX1NUQVRVU19GQUlMRUQQBBIfChtQUk9DRVNTSU5HX1NUQVRVU19DQU5DRUxMRUQQBSq7AQoQVHJ1bmNhdGlvblJlYXNvbhIhCh1UUlVOQ0FUSU9OX1JFQVNPTl9VTlNQRUNJRklFRBAAEiIKHlRSVU5DQVRJT05fUkVBU09OX01BWF9TRVFVRU5DRRABEh8KG1RSVU5DQVRJT05fUkVBU09OX01BWF9JVEVNUxACEh8KG1RSVU5DQVRJT05fUkVBU09OX01BWF9CWVRFUxADEh4KGlRSVU5DQVRJT05fUkVBU09OX0RFQURMSU5FEAQqVQoKQW5jaG9yS2luZBIUChBBTkNIT1JfS0lORF9URVhUEAASFwoTQU5DSE9SX0tJTkRfQUxJR05FRBABEhgKFEFOQ0hPUl9LSU5EX0RPQ1VNRU5UEAIqdwoLU3Bhbk91dGNvbWUSHAoYU1BBTl9PVVRDT01FX1VOU1BFQ0lGSUVEEAASFgoSU1BBTl9PVVRDT01FX0VYQUNUEAESGAoUU1BBTl9PVVRDT01FX1dJREVORUQQAhIYChRTUEFOX09VVENPTUVfREVMRVRFRBADKqcJCglQaWlLaW5kSWQSGwoXUElJX0tJTkRfSURfVU5TUEVDSUZJRUQQABITCg9QSUlfS0lORF9JRF9KV1QQARIeChpQSUlfS0lORF9JRF9BV1NfQUNDRVNTX0tFWRACEhwKGFBJSV9LSU5EX0lEX0dJVEhVQl9UT0tFThADEh4KGlBJSV9LSU5EX0lEX1VSTF9DUkVERU5USUFMEAQSFQoRUElJX0tJTkRfSURfRU1BSUwQBRIUChBQSUlfS0lORF9JRF9JQkFOEAYSFAoQUElJX0tJTkRfSURfSU1FSRAHEhQKEFBJSV9LSU5EX0lEX0NBUkQQCBIbChdQSUlfS0lORF9JRF9CVENfQUREUkVTUxAJEhsKF1BJSV9LSU5EX0lEX0VUSF9BRERSRVNTEAoSEwoPUElJX0tJTkRfSURfTUFDEAsSFAoQUElJX0tJTkRfSURfSVBWNhAMEhQKEFBJSV9LSU5EX0lEX0lQVjQQDRIWChJQSUlfS0lORF9JRF9VU19TU04QDhIXChNQSUlfS0lORF9JRF9VU19JVElOEA8SFgoSUElJX0tJTkRfSURfVUtfTkhTEBASHAoYUElJX0tJTkRfSURfREVfU1RFVUVSX0lEEBESFgoSUElJX0tJTkRfSURfRVNfRE5JEBISFgoSUElJX0tJTkRfSURfRVNfTklFEBMSFgoSUElJX0tJTkRfSURfRVNfQ0lGEBQSIgoeUElJX0tJTkRfSURfREVfUEVSU09OQUxBVVNXRUlTEBUSFgoSUElJX0tJTkRfSURfRlJfTklSEBYSGAoUUElJX0tJTkRfSURfRlJfU0lSRU4QFxIYChRQSUlfS0lORF9JRF9GUl9TSVJFVBAYEhYKElBJSV9LSU5EX0lEX0JSX0NQRhAZEhcKE1BJSV9LSU5EX0lEX0JSX0NOUEoQGhITCg9QSUlfS0lORF9JRF9CSUMQGxIWChJQSUlfS0lORF9JRF9DQV9TSU4QHBIbChdQSUlfS0lORF9JRF9BQkFfUk9VVElORxAdEhUKEVBJSV9LSU5EX0lEX1BIT05FEB4SEwoPUElJX0tJTkRfSURfVklOEB8SHwobUElJX0tJTkRfSURfVFJBQ0tJTkdfTlVNQkVSECASFgoSUElJX0tJTkRfSURfVVNfRUlOECESEwoPUElJX0tJTkRfSURfVVJMECISGwoXUElJX0tJTkRfSURfVVNfUEFTU1BPUlQQIxIiCh5QSUlfS0lORF9JRF9VU19EUklWRVJTX0xJQ0VOQ0UQJBIWChJQSUlfS0lORF9JRF9VU19aSVAQJRIfChtQSUlfS0lORF9JRF9QSE9ORV9FWFRFTlNJT04QJhITCg9QSUlfS0lORF9JRF9BR0UQJxIeChpQSUlfS0lORF9JRF9TVFJFRVRfQUREUkVTUxAoEhQKEFBJSV9LSU5EX0lEX0RBVEUQKRIYChRQSUlfS0lORF9JRF9DVVJSRU5DWRAqEhUKEVBJSV9LSU5EX0lEX1NUQVRFECsSFgoSUElJX0tJTkRfSURfQ09VTlRZECwSFAoQUElJX0tJTkRfSURfQ0lUWRAtKscBChFQaWlDb25maWRlbmNlVGllchIjCh9QSUlfQ09ORklERU5DRV9USUVSX1VOU1BFQ0lGSUVEEAASHgoaUElJX0NPTkZJREVOQ0VfVElFUl9GT1JNQVQQARIgChxQSUlfQ09ORklERU5DRV9USUVSX0NIRUNLU1VNEAISKQolUElJX0NPTkZJREVOQ0VfVElFUl9MQUJFTExFRF9DSEVDS1NVTRADEiAKHFBJSV9DT05GSURFTkNFX1RJRVJfTEFCRUxMRUQQBCqvBQoUUGlpQ2hlY2tzdW1BbGdvcml0aG0SJgoiUElJX0NIRUNLU1VNX0FMR09SSVRITV9VTlNQRUNJRklFRBAAEh8KG1BJSV9DSEVDS1NVTV9BTEdPUklUSE1fTFVIThABEiAKHFBJSV9DSEVDS1NVTV9BTEdPUklUSE1fTU9EOTcQAhIgChxQSUlfQ0hFQ0tTVU1fQUxHT1JJVEhNX01PRDExEAMSIAocUElJX0NIRUNLU1VNX0FMR09SSVRITV9NT0QyMxAEEiEKHVBJSV9DSEVDS1NVTV9BTEdPUklUSE1fRVNfQ0lGEAUSKwonUElJX0NIRUNLU1VNX0FMR09SSVRITV9JU083MDY0X01PRDExXzEwEAYSIwofUElJX0NIRUNLU1VNX0FMR09SSVRITV9JQ0FPOTMwMxAHEiYKIlBJSV9DSEVDS1NVTV9BTEdPUklUSE1fQkFTRTU4Q0hFQ0sQCBIhCh1QSUlfQ0hFQ0tTVU1fQUxHT1JJVEhNX0JFQ0gzMhAJEiAKHFBJSV9DSEVDS1NVTV9BTEdPUklUSE1fRUlQNTUQChImCiJQSUlfQ0hFQ0tTVU1fQUxHT1JJVEhNX0FCQV9XRUlHSFRTEAsSIAocUElJX0NIRUNLU1VNX0FMR09SSVRITV9PVEhFUhAMEigKJFBJSV9DSEVDS1NVTV9BTEdPUklUSE1fTEFfUE9TVEVfTU9ENRANEh4KGlBJSV9DSEVDS1NVTV9BTEdPUklUSE1fVklOEA4SJAogUElJX0NIRUNLU1VNX0FMR09SSVRITV9VUFNfTU9EMTAQDxImCiJQSUlfQ0hFQ0tTVU1fQUxHT1JJVEhNX0ZFREVYX01PRDExEBASJAogUElJX0NIRUNLU1VNX0FMR09SSVRITV9HUzFfTU9EMTAQESqGAQoMUGlpU2NvcmVLaW5kEh4KGlBJSV9TQ09SRV9LSU5EX1VOU1BFQ0lGSUVEEAASHgoaUElJX1NDT1JFX0tJTkRfUFJPQkFCSUxJVFkQARIYChRQSUlfU0NPUkVfS0lORF9MT0dJVBACEhwKGFBJSV9TQ09SRV9LSU5EX0hFVVJJU1RJQxADKrMBChFQaWlXaXRoaGVsZFJlYXNvbhIjCh9QSUlfV0lUSEhFTERfUkVBU09OX1VOU1BFQ0lGSUVEEAASJQohUElJX1dJVEhIRUxEX1JFQVNPTl9OT1RfUkVRVUVTVEVEEAESIwofUElJX1dJVEhIRUxEX1JFQVNPTl9OT1RfR1JBTlRFRBACEi0KKVBJSV9XSVRISEVMRF9SRUFTT05fTk9UX0FMTE9XRURfQllfUE9MSUNZEAMqngEKDFBpaVZhbHVlRm9ybRIeChpQSUlfVkFMVUVfRk9STV9VTlNQRUNJRklFRBAAEhsKF1BJSV9WQUxVRV9GT1JNX1dJVEhIRUxEEAESGAoUUElJX1ZBTFVFX0ZPUk1fVE9LRU4QAhIdChlQSUlfVkFMVUVfRk9STV9DSVBIRVJURVhUEAMSGAoUUElJX1ZBTFVFX0ZPUk1fQ0xFQVIQBCqiAQoPUGlpUmVqZWN0UmVhc29uEiEKHVBJSV9SRUpFQ1RfUkVBU09OX1VOU1BFQ0lGSUVEEAASJAogUElJX1JFSkVDVF9SRUFTT05fTEFCRUxfUkVRVUlSRUQQARIfChtQSUlfUkVKRUNUX1JFQVNPTl9USFJFU0hPTEQQAhIlCiFQSUlfUkVKRUNUX1JFQVNPTl9SVUxFX1BSRUNFREVOQ0UQAyqFAQoNUGlpQWxsb3dTY29wZRIfChtQSUlfQUxMT1dfU0NPUEVfVU5TUEVDSUZJRUQQABIaChZQSUlfQUxMT1dfU0NPUEVfR0xPQkFMEAESGAoUUElJX0FMTE9XX1NDT1BFX0tJTkQQAhIdChlQSUlfQUxMT1dfU0NPUEVfRU5DTE9TSU5HEAMqggQKC1BpaVN0cmF0ZWd5EhwKGFBJSV9TVFJBVEVHWV9VTlNQRUNJRklFRBAAEhUKEVBJSV9TVFJBVEVHWV9NQVNLEAESGgoWUElJX1NUUkFURUdZX1BTRVVET05ZTRACEhUKEVBJSV9TVFJBVEVHWV9ITUFDEAMSFwoTUElJX1NUUkFURUdZX0ZPUk1BVBAEEhcKE1BJSV9TVFJBVEVHWV9TVEFUSUMQBRIXChNQSUlfU1RSQVRFR1lfU0hBMjU2EAYSFAoQUElJX1NUUkFURUdZX01BUBAHEhkKFVBJSV9TVFJBVEVHWV9UUlVOQ0FURRAIEhsKF1BJSV9TVFJBVEVHWV9BQkJSRVZJQVRFEAkSHAoYUElJX1NUUkFURUdZX0FFU18yNTZfR0NNEAoSFAoQUElJX1NUUkFURUdZX0ZGMRALEiAKHFBJSV9TVFJBVEVHWV9aSVBfU0FGRV9IQVJCT1IQDBIgChxQSUlfU1RSQVRFR1lfQUdFX1NBRkVfSEFSQk9SEA0SGgoWUElJX1NUUkFURUdZX0RBVEVfWUVBUhAOEhsKF1BJSV9TVFJBVEVHWV9EQVRFX1NISUZUEA8SHgoaUElJX1NUUkFURUdZX0RBVEVfUkVMQVRJVkUQEBIhCh1QSUlfU1RSQVRFR1lfREFURV9TQUZFX0hBUkJPUhARKrABCgxQaWlSaXNrTGV2ZWwSHgoaUElJX1JJU0tfTEVWRUxfVU5TUEVDSUZJRUQQABIXChNQSUlfUklTS19MRVZFTF9OT05FEAESFgoSUElJX1JJU0tfTEVWRUxfTE9XEAISGQoVUElJX1JJU0tfTEVWRUxfTUVESVVNEAMSFwoTUElJX1JJU0tfTEVWRUxfSElHSBAEEhsKF1BJSV9SSVNLX0xFVkVMX0NSSVRJQ0FMEAUqjAEKC1BpaVNldmVyaXR5EhwKGFBJSV9TRVZFUklUWV9VTlNQRUNJRklFRBAAEhQKEFBJSV9TRVZFUklUWV9MT1cQARIXChNQSUlfU0VWRVJJVFlfTUVESVVNEAISFQoRUElJX1NFVkVSSVRZX0hJR0gQAxIZChVQSUlfU0VWRVJJVFlfQ1JJVElDQUwQBCrTAQoTUGlpU3VnZ2VzdGVkUmV3cml0ZRIlCiFQSUlfU1VHR0VTVEVEX1JFV1JJVEVfVU5TUEVDSUZJRUQQABIeChpQSUlfU1VHR0VTVEVEX1JFV1JJVEVfTUFTSxABEioKJlBJSV9TVUdHRVNURURfUkVXUklURV9NQVNLX0tFRVBfRk9STUFUEAISHwobUElJX1NVR0dFU1RFRF9SRVdSSVRFX0xBQkVMEAMSKAokUElJX1NVR0dFU1RFRF9SRVdSSVRFX0tFRVBfTEFTVF9GT1VSEARiBnByb3RvMw");
    TypedAnnotationSchema = /* @__PURE__ */ messageDesc(file_turbo_typed_annotations, 148);
    LayerWireStatus = /* @__PURE__ */ ((LayerWireStatus2) => {
      LayerWireStatus2[LayerWireStatus2["UNSPECIFIED"] = 0] = "UNSPECIFIED";
      LayerWireStatus2[LayerWireStatus2["OK"] = 1] = "OK";
      LayerWireStatus2[LayerWireStatus2["SKIPPED"] = 2] = "SKIPPED";
      LayerWireStatus2[LayerWireStatus2["FAILED"] = 3] = "FAILED";
      return LayerWireStatus2;
    })(LayerWireStatus || {});
    LayerErrorKind = /* @__PURE__ */ ((LayerErrorKind2) => {
      LayerErrorKind2[LayerErrorKind2["UNSPECIFIED"] = 0] = "UNSPECIFIED";
      LayerErrorKind2[LayerErrorKind2["DECLINED"] = 1] = "DECLINED";
      LayerErrorKind2[LayerErrorKind2["UPSTREAM"] = 2] = "UPSTREAM";
      LayerErrorKind2[LayerErrorKind2["MISSING"] = 3] = "MISSING";
      LayerErrorKind2[LayerErrorKind2["DUPLICATE"] = 4] = "DUPLICATE";
      LayerErrorKind2[LayerErrorKind2["CLASH"] = 5] = "CLASH";
      LayerErrorKind2[LayerErrorKind2["BOUNDS"] = 6] = "BOUNDS";
      LayerErrorKind2[LayerErrorKind2["MISALIGNED"] = 7] = "MISALIGNED";
      LayerErrorKind2[LayerErrorKind2["UNALIGNED"] = 8] = "UNALIGNED";
      LayerErrorKind2[LayerErrorKind2["INVALID"] = 9] = "INVALID";
      LayerErrorKind2[LayerErrorKind2["PIPELINE"] = 10] = "PIPELINE";
      LayerErrorKind2[LayerErrorKind2["ANNOTATOR"] = 11] = "ANNOTATOR";
      LayerErrorKind2[LayerErrorKind2["PANIC"] = 12] = "PANIC";
      LayerErrorKind2[LayerErrorKind2["OFFSET"] = 13] = "OFFSET";
      LayerErrorKind2[LayerErrorKind2["SOURCE"] = 14] = "SOURCE";
      LayerErrorKind2[LayerErrorKind2["LIMIT"] = 15] = "LIMIT";
      return LayerErrorKind2;
    })(LayerErrorKind || {});
  }
});

// demo/web/src/gen/turbo_search_projection_pb.ts
var file_turbo_search_projection;
var init_turbo_search_projection_pb = __esm({
  "demo/web/src/gen/turbo_search_projection_pb.ts"() {
    "use strict";
    init_codegenv2();
    init_turbo_typed_annotations_pb();
    file_turbo_search_projection = /* @__PURE__ */ fileDesc("Ch10dXJib19zZWFyY2hfcHJvamVjdGlvbi5wcm90bxIPdHVyYm8ucmVzdWx0LnYxIsQCChxQcm9qZWN0U2VhcmNoRG9jdW1lbnRSZXF1ZXN0Eg4KBmRvY19pZBgBIAEoCRINCgVncmFwaBgCIAEoDBIMCgR2aWV3GAMgASgNEiwKB29mZnNldHMYBCABKA4yGy50dXJiby5yZXN1bHQudjEuT2Zmc2V0TW9kZRI1CgpwaWlfb3V0cHV0GAUgASgLMiEudHVyYm8ucmVzdWx0LnYxLlBpaU91dHB1dE9wdGlvbnMSMwoHYmluZGluZxgGIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5JbnB1dEJpbmRpbmdIAIgBARIeChZhbmFseXplcl9jb25maWdfZGlnZXN0GAcgASgMEhcKD21lYXN1cmVfcXVhbGl0eRgIIAEoCBIYChBxdWFsaXR5X2xhbmd1YWdlGAkgASgJQgoKCF9iaW5kaW5nIpcBChRWaWV3QWxpZ25tZW50U3VtbWFyeRIPCgd2aWV3X2lkGAEgASgNEgwKBG5hbWUYAiABKAkSGAoLcGFyZW50X3ZpZXcYAyABKA1IAIgBARISCgp1dGY4X2J5dGVzGAQgASgNEhMKC3RleHRfc2hhMjU2GAUgASgMEg0KBWxvc3N5GAYgASgIQg4KDF9wYXJlbnRfdmlldyKAAgoWU2VhcmNoUmVwbGF5UHJvdmVuYW5jZRItCgVpbnB1dBgBIAEoCzIeLnR1cmJvLnJlc3VsdC52MS5JbnB1dElkZW50aXR5Ei8KBnJlc3VsdBgCIAEoCzIfLnR1cmJvLnJlc3VsdC52MS5SZXN1bHRJZGVudGl0eRI0CgV2aWV3cxgDIAMoCzIlLnR1cmJvLnJlc3VsdC52MS5WaWV3QWxpZ25tZW50U3VtbWFyeRIwCgZtb2RlbHMYBCADKAsyIC50dXJiby5yZXN1bHQudjEuTW9kZWxQcm92ZW5hbmNlEh4KFmFuYWx5emVyX2NvbmZpZ19kaWdlc3QYBSABKAwisgEKEVNlYXJjaFNlbnRlbmNlUm93Eg0KBWluZGV4GAEgASgNEhIKCnNwYW5fc3RhcnQYAiABKA0SEAoIc3Bhbl9lbmQYAyABKA0SHQoQYm9pbGVycGxhdGVfa2luZBgEIAEoCUgAiAEBEh4KEWJvaWxlcnBsYXRlX3Njb3JlGAUgASgCSAGIAQFCEwoRX2JvaWxlcnBsYXRlX2tpbmRCFAoSX2JvaWxlcnBsYXRlX3Njb3JlIosBCg9TZWFyY2hTa2V0Y2hSb3cSDwoHc2hpbmdsZRgBIAEoDRINCgV3b3JkcxgCIAEoDRIQCghleGFjdF9sbxgDIAEoBhIQCghleGFjdF9oaRgEIAEoBhISCgpzaGFwZV9oYXNoGAUgASgGEg8KB3NpbWhhc2gYBiABKAYSDwoHbWluaGFzaBgHIAMoDSKtAwoOU2VhcmNoQ2h1bmtSb3cSDQoFaW5kZXgYASABKA0SEgoKc3Bhbl9zdGFydBgCIAEoDRIQCghzcGFuX2VuZBgDIAEoDRINCgVsZXZlbBgEIAEoDRIZCgxwYXJlbnRfaW5kZXgYBSABKA1IAIgBARIWCg5zZW50ZW5jZV9zdGFydBgGIAEoDRIUCgxzZW50ZW5jZV9lbmQYByABKA0SEgoKY3V0X3JlYXNvbhgIIAEoCRISCgpjdXRfbWFyZ2luGAkgASgDEhQKDG1vZGVsX3Rva2VucxgKIAEoDRITCgtvdmVyX2J1ZGdldBgLIAEoCBIdChBib2lsZXJwbGF0ZV9raW5kGAwgASgJSAGIAQESHgoRYm9pbGVycGxhdGVfc2NvcmUYDSABKAJIAogBARI1CgZza2V0Y2gYDiABKAsyIC50dXJiby5yZXN1bHQudjEuU2VhcmNoU2tldGNoUm93SAOIAQFCDwoNX3BhcmVudF9pbmRleEITChFfYm9pbGVycGxhdGVfa2luZEIUChJfYm9pbGVycGxhdGVfc2NvcmVCCQoHX3NrZXRjaCK2AQoSU2VhcmNoTGV4aWNhbFRva2VuEhAKCGluc3RhbmNlGAEgASgJEgwKBHRlcm0YAiABKAkSCwoDcG9zGAMgASgNEg8KB3Bvc19sZW4YBCABKA0SEgoKc3Bhbl9zdGFydBgFIAEoDRIQCghzcGFuX2VuZBgGIAEoDRIbCg5zZW50ZW5jZV9pbmRleBgHIAEoDUgAiAEBEgwKBGtpbmQYCCABKAlCEQoPX3NlbnRlbmNlX2luZGV4IqwBChBTZWFyY2hNb25leVZhbHVlEhIKCnNwYW5fc3RhcnQYASABKA0SEAoIc3Bhbl9lbmQYAiABKA0SEAoIY3VycmVuY3kYAyABKAkSFwoKYW1vdW50X2Y2NBgEIAEoAUgAiAEBEhQKDHBsYWluX2Ftb3VudBgFIAEoCRILCgNwZXIYBiABKAkSFQoNZWNiX2NvbnZlcnRlZBgHIAEoCEINCgtfYW1vdW50X2Y2NCKYAQoTU2VhcmNoUXVhbnRpdHlWYWx1ZRISCgpzcGFuX3N0YXJ0GAEgASgNEhAKCHNwYW5fZW5kGAIgASgNEgwKBHVuaXQYAyABKAkSFgoJdmFsdWVfZjY0GAQgASgBSACIAQESEwoLcGxhaW5fdmFsdWUYBSABKAkSEgoKaXNfcGVyY2VudBgGIAEoCEIMCgpfdmFsdWVfZjY0Il0KDVNlYXJjaFV0Y0RhdGUSCwoDaXNvGAEgASgJEhUKDWVwb2NoX3NlY29uZHMYAiABKAMSDAoEeWVhchgDIAEoBRINCgVtb250aBgEIAEoDRILCgNkYXkYBSABKA0i3QEKE1NlYXJjaFRlbXBvcmFsUmFuZ2USEgoKc3Bhbl9zdGFydBgBIAEoDRIQCghzcGFuX2VuZBgCIAEoDRITCgtncmFudWxhcml0eRgDIAEoCRIOCgZvcmlnaW4YBCABKAkSCwoDaXNvGAUgASgJEiAKE3N0YXJ0X2Vwb2NoX3NlY29uZHMYBiABKANIAIgBARIeChFlbmRfZXBvY2hfc2Vjb25kcxgHIAEoA0gBiAEBQhYKFF9zdGFydF9lcG9jaF9zZWNvbmRzQhQKEl9lbmRfZXBvY2hfc2Vjb25kcyL8AQoPU2VhcmNoVGltZVJhbmdlEhIKCnNwYW5fc3RhcnQYASABKA0SEAoIc3Bhbl9lbmQYAiABKA0SDAoEa2luZBgDIAEoCRINCgVncmFpbhgEIAEoCRINCgV0aW1leBgFIAEoCRIbCg5zdGFydF9lcG9jaF9tcxgGIAEoA0gAiAEBEhkKDGVuZF9lcG9jaF9tcxgHIAEoA0gBiAEBEhgKC2R1cmF0aW9uX21zGAggASgDSAKIAQESEQoJYW1iaWd1b3VzGAkgASgIQhEKD19zdGFydF9lcG9jaF9tc0IPCg1fZW5kX2Vwb2NoX21zQg4KDF9kdXJhdGlvbl9tcyLCAgocU2VhcmNoTnVtZXJpY1RlbXBvcmFsQ29sdW1ucxIwCgVtb25leRgBIAMoCzIhLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hNb25leVZhbHVlEjgKCnF1YW50aXRpZXMYAiADKAsyJC50dXJiby5yZXN1bHQudjEuU2VhcmNoUXVhbnRpdHlWYWx1ZRI6Cg1kb2N1bWVudF9kYXRlGAMgASgLMh4udHVyYm8ucmVzdWx0LnYxLlNlYXJjaFV0Y0RhdGVIAIgBARI3Cgl0ZW1wb3JhbHMYBCADKAsyJC50dXJiby5yZXN1bHQudjEuU2VhcmNoVGVtcG9yYWxSYW5nZRIvCgV0aW1lcxgFIAMoCzIgLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hUaW1lUmFuZ2VCEAoOX2RvY3VtZW50X2RhdGUiSQoNU2VhcmNoR2VvQmJveBIMCgR3ZXN0GAEgASgBEg0KBXNvdXRoGAIgASgBEgwKBGVhc3QYAyABKAESDQoFbm9ydGgYBCABKAEi4QIKDlNlYXJjaEdlb1BvaW50EhIKCnNwYW5fc3RhcnQYASABKA0SEAoIc3Bhbl9lbmQYAiABKA0SDgoGc291cmNlGAMgASgJEhEKCXJlY29yZF9pZBgEIAEoCRIWCg5jYW5vbmljYWxfbmFtZRgFIAEoCRIVCg1mZWF0dXJlX2NsYXNzGAYgASgJEhQKDGNvdW50cnlfY29kZRgHIAEoCRIQCghsYXRpdHVkZRgIIAEoARIRCglsb25naXR1ZGUYCSABKAESMQoEYmJveBgKIAEoCzIeLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hHZW9CYm94SACIAQESOAoLY29udGFpbm1lbnQYCyADKAsyIy50dXJiby5yZXN1bHQudjEuUGxhY2VBbmNlc3RvclByb3RvEhIKCnNwaW5lX3BhdGgYDCABKAkSEgoKY29uZmlkZW5jZRgNIAEoAUIHCgVfYmJveCLKAQoRU2VhcmNoQ2F0ZWdvcnlSb3cSDQoFc2NvcGUYASABKAkSDgoGdGFnc2V0GAIgASgJEhIKCmJlc3RfbGFiZWwYAyABKAkSEQoJYWJzdGFpbmVkGAQgASgIEhgKC3Byb2JhYmlsaXR5GAUgASgBSACIAQESEAoIc2VsZWN0ZWQYBiADKAkSMwoGc2NvcmVzGAcgAygLMiMudHVyYm8ucmVzdWx0LnYxLkNhdGVnb3J5U2NvcmVQcm90b0IOCgxfcHJvYmFiaWxpdHkipgEKE1NlYXJjaEFzcGVjdFN1bW1hcnkSEgoKc3Bhbl9zdGFydBgBIAEoDRIQCghzcGFuX2VuZBgCIAEoDRIVCghjYXRlZ29yeRgDIAEoCUgAiAEBEhAKCHBvbGFyaXR5GAQgASgJEhAKCHBvc2l0aXZlGAUgASgBEhAKCG5lZ2F0aXZlGAYgASgBEg8KB25ldXRyYWwYByABKAFCCwoJX2NhdGVnb3J5IuwBChdTZWFyY2hDYXRlZ29yeVNlbnRpbWVudBI2CgpjYXRlZ29yaWVzGAEgAygLMiIudHVyYm8ucmVzdWx0LnYxLlNlYXJjaENhdGVnb3J5Um93EhwKD3NlbnRpbWVudF9sYWJlbBgCIAEoCUgAiAEBEhwKD3NlbnRpbWVudF9zY29yZRgDIAEoAUgBiAEBEjUKB2FzcGVjdHMYBCADKAsyJC50dXJiby5yZXN1bHQudjEuU2VhcmNoQXNwZWN0U3VtbWFyeUISChBfc2VudGltZW50X2xhYmVsQhIKEF9zZW50aW1lbnRfc2NvcmUieAoUU2VhcmNoU3BhblF1YWxpdHlSb3cSEgoKc3Bhbl9zdGFydBgBIAEoDRIQCghzcGFuX2VuZBgCIAEoDRI6CgdtZXRyaWNzGAMgASgLMikudHVyYm8ucmVzdWx0LnYxLlF1YWxpdHlNZXRyaWNzQW5ub3RhdGlvbiLbBAoYU2VhcmNoUXVhbGl0eU1lYXN1cmVtZW50EjAKBGtpbmQYASABKA4yIi50dXJiby5yZXN1bHQudjEuU2VhcmNoUXVhbGl0eUtpbmQSNQoFc3RhdGUYAiABKA4yJi50dXJiby5yZXN1bHQudjEuU2VhcmNoQXNzZXNzbWVudFN0YXRlEjkKCnByb3ZlbmFuY2UYAyABKAsyIC50dXJiby5yZXN1bHQudjEuTGF5ZXJQcm92ZW5hbmNlSACIAQESFQoNbGluZWFnZV92aWV3cxgEIAMoDRIvCgVlcnJvchgFIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5MYXllckVycm9ySAGIAQESHgoRd29yc3Rfbm9pc2Vfc2NvcmUYBiABKAFIAogBARIeChF1bmlvbl9ub2lzZV9jaGFycxgHIAEoA0gDiAEBEhsKDmFydGlmYWN0X2NvdW50GAggASgDSASIAQESPwoHbWV0cmljcxgJIAEoCzIpLnR1cmJvLnJlc3VsdC52MS5RdWFsaXR5TWV0cmljc0Fubm90YXRpb25IBYgBARI0CgVzcGFucxgKIAMoCzIlLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hTcGFuUXVhbGl0eVJvdxIbChNzZW50ZW5jZXNfbW9kZWxfcmVmGAsgASgJQg0KC19wcm92ZW5hbmNlQggKBl9lcnJvckIUChJfd29yc3Rfbm9pc2Vfc2NvcmVCFAoSX3VuaW9uX25vaXNlX2NoYXJzQhEKD19hcnRpZmFjdF9jb3VudEIKCghfbWV0cmljcyLVAQoRU2VhcmNoVmlld1F1YWxpdHkSNAoEcm9sZRgBIAEoDjImLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hRdWFsaXR5Vmlld1JvbGUSDwoHdmlld19pZBgCIAEoDRIRCgl2aWV3X25hbWUYAyABKAkSEwoLdGV4dF9zaGEyNTYYBCABKAwSPwoMbWVhc3VyZW1lbnRzGAUgAygLMikudHVyYm8ucmVzdWx0LnYxLlNlYXJjaFF1YWxpdHlNZWFzdXJlbWVudBIQCgh0ZXh0X2xlbhgGIAEoDSK8BAoUU2VhcmNoUXVhbGl0eVN1bW1hcnkSOwoLbm9pc2Vfc3RhdGUYASABKA4yJi50dXJiby5yZXN1bHQudjEuU2VhcmNoQXNzZXNzbWVudFN0YXRlEj8KD2FydGlmYWN0c19zdGF0ZRgCIAEoDjImLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hBc3Nlc3NtZW50U3RhdGUSQgoSdGV4dF9xdWFsaXR5X3N0YXRlGAMgASgOMiYudHVyYm8ucmVzdWx0LnYxLlNlYXJjaEFzc2Vzc21lbnRTdGF0ZRIZChF3b3JzdF9ub2lzZV9zY29yZRgEIAEoARIZChF1bmlvbl9ub2lzZV9jaGFycxgFIAEoAxIWCg5hcnRpZmFjdF9jb3VudBgGIAEoAxI/CgdtZXRyaWNzGAcgASgLMikudHVyYm8ucmVzdWx0LnYxLlF1YWxpdHlNZXRyaWNzQW5ub3RhdGlvbkgAiAEBEjUKC25vaXNlX2Vycm9yGAggASgLMhsudHVyYm8ucmVzdWx0LnYxLkxheWVyRXJyb3JIAYgBARI5Cg9hcnRpZmFjdHNfZXJyb3IYCSABKAsyGy50dXJiby5yZXN1bHQudjEuTGF5ZXJFcnJvckgCiAEBEjEKBXZpZXdzGAogAygLMiIudHVyYm8ucmVzdWx0LnYxLlNlYXJjaFZpZXdRdWFsaXR5QgoKCF9tZXRyaWNzQg4KDF9ub2lzZV9lcnJvckISChBfYXJ0aWZhY3RzX2Vycm9yIpUCChJTZWFyY2hMaW5rZWRFbnRpdHkSFAoMZW50aXR5X2luZGV4GAEgASgNEhIKCnNwYW5fc3RhcnQYAiABKA0SEAoIc3Bhbl9lbmQYAyABKA0SEwoLZW50aXR5X2tpbmQYBCABKAkSEgoFa2JfaWQYBSABKAlIAIgBARITCgtwcm92aWRlcl9pZBgGIAEoCRIWCg5jYW5vbmljYWxfbmFtZRgHIAEoCRIVCg1tYXRjaGVkX2FsaWFzGAggASgJEg0KBXNjb3JlGAkgASgBEhAKCHBvbGFyaXR5GAogASgJEhEKCWVwaXN0ZW1pYxgLIAEoCRIQCgNjdWUYDCABKAlIAYgBAUIICgZfa2JfaWRCBgoEX2N1ZSK9AQoWU2VhcmNoRW50aXR5UG9sYXJpdGllcxI1CghhZmZpcm1lZBgBIAMoCzIjLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hMaW5rZWRFbnRpdHkSNAoHbmVnYXRlZBgCIAMoCzIjLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hMaW5rZWRFbnRpdHkSNgoJdW5jZXJ0YWluGAMgAygLMiMudHVyYm8ucmVzdWx0LnYxLlNlYXJjaExpbmtlZEVudGl0eSL0BQoYU2VhcmNoRG9jdW1lbnRQcm9qZWN0aW9uEg4KBmRvY19pZBgBIAEoCRITCgt0YXJnZXRfdmlldxgCIAEoDRIwCgtvZmZzZXRfbW9kZRgDIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEhcKD3RhcmdldF90ZXh0X2xlbhgEIAEoDRI7Cgpwcm92ZW5hbmNlGAUgASgLMicudHVyYm8ucmVzdWx0LnYxLlNlYXJjaFJlcGxheVByb3ZlbmFuY2USNQoJc2VudGVuY2VzGAYgAygLMiIudHVyYm8ucmVzdWx0LnYxLlNlYXJjaFNlbnRlbmNlUm93Ei8KBmNodW5rcxgHIAMoCzIfLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hDaHVua1JvdxIzCgZ0b2tlbnMYCCADKAsyIy50dXJiby5yZXN1bHQudjEuU2VhcmNoTGV4aWNhbFRva2VuEkcKEG51bWVyaWNfdGVtcG9yYWwYCSABKAsyLS50dXJiby5yZXN1bHQudjEuU2VhcmNoTnVtZXJpY1RlbXBvcmFsQ29sdW1ucxI2Cg1nZW9fbG9jYXRpb25zGAogAygLMh8udHVyYm8ucmVzdWx0LnYxLlNlYXJjaEdlb1BvaW50EkYKFGNhdGVnb3JpZXNfc2VudGltZW50GAsgASgLMigudHVyYm8ucmVzdWx0LnYxLlNlYXJjaENhdGVnb3J5U2VudGltZW50EjYKB3F1YWxpdHkYDCABKAsyJS50dXJiby5yZXN1bHQudjEuU2VhcmNoUXVhbGl0eVN1bW1hcnkSOQoIZW50aXRpZXMYDSABKAsyJy50dXJiby5yZXN1bHQudjEuU2VhcmNoRW50aXR5UG9sYXJpdGllcxI+Cg9kb2N1bWVudF9za2V0Y2gYDiABKAsyIC50dXJiby5yZXN1bHQudjEuU2VhcmNoU2tldGNoUm93SACIAQFCEgoQX2RvY3VtZW50X3NrZXRjaCqvAQoVU2VhcmNoQXNzZXNzbWVudFN0YXRlEiYKIlNFQVJDSF9BU1NFU1NNRU5UX1NUQVRFX1VOQVNTRVNTRUQQABIkCiBTRUFSQ0hfQVNTRVNTTUVOVF9TVEFURV9BU1NFU1NFRBABEiIKHlNFQVJDSF9BU1NFU1NNRU5UX1NUQVRFX0ZBSUxFRBACEiQKIFNFQVJDSF9BU1NFU1NNRU5UX1NUQVRFX1dJVEhIRUxEEAMqkAEKFVNlYXJjaFF1YWxpdHlWaWV3Um9sZRIoCiRTRUFSQ0hfUVVBTElUWV9WSUVXX1JPTEVfVU5TUEVDSUZJRUQQABIlCiFTRUFSQ0hfUVVBTElUWV9WSUVXX1JPTEVfT1JJR0lOQUwQARImCiJTRUFSQ0hfUVVBTElUWV9WSUVXX1JPTEVfUkVXUklUVEVOEAIqxgEKEVNlYXJjaFF1YWxpdHlLaW5kEiMKH1NFQVJDSF9RVUFMSVRZX0tJTkRfVU5TUEVDSUZJRUQQABIdChlTRUFSQ0hfUVVBTElUWV9LSU5EX05PSVNFEAESIQodU0VBUkNIX1FVQUxJVFlfS0lORF9BUlRJRkFDVFMQAhIkCiBTRUFSQ0hfUVVBTElUWV9LSU5EX1RFWFRfUVVBTElUWRADEiQKIFNFQVJDSF9RVUFMSVRZX0tJTkRfU1BBTl9RVUFMSVRZEARiBnByb3RvMw", [file_turbo_typed_annotations]);
  }
});

// demo/web/src/gen/turbo_analyze_query_pb.ts
var file_turbo_analyze_query;
var init_turbo_analyze_query_pb = __esm({
  "demo/web/src/gen/turbo_analyze_query_pb.ts"() {
    "use strict";
    init_codegenv2();
    init_turbo_typed_annotations_pb();
    init_turbo_search_projection_pb();
    file_turbo_analyze_query = /* @__PURE__ */ fileDesc("Chl0dXJib19hbmFseXplX3F1ZXJ5LnByb3RvEg90dXJiby5yZXN1bHQudjEiUgoVUXVlcnlTeW5vbnltUnVsZVByb3RvEg8KB3RyaWdnZXIYASADKAkSEQoJZXhwYW5zaW9uGAIgAygJEhUKDWJpZGlyZWN0aW9uYWwYAyABKAgiqAIKFlF1ZXJ5RmllbGRQcm9maWxlUHJvdG8SDQoFZmllbGQYASABKAkSPAoJdG9rZW5pemVyGAIgASgOMikudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5RmllbGRUb2tlbml6ZXJQcm90bxI2Cgl0ZXJtX2Zvcm0YAyABKA4yIy50dXJiby5yZXN1bHQudjEuUXVlcnlUZXJtRm9ybVByb3RvEhAKCGxhbmd1YWdlGAQgASgJEhYKDmtlZXBfaW52aXNpYmxlGAUgASgIEiUKHWluY2x1ZGVfc3RvcHdvcmRzX2luX3Jlc2lkdWFsGAYgASgIEjgKCHN5bm9ueW1zGAcgAygLMiYudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5U3lub255bVJ1bGVQcm90byKkAQoVUXVlcnlEZW5zZVRhcmdldFByb3RvEhEKCXRhcmdldF9pZBgBIAEoCRINCgVtb2RlbBgCIAEoCRIXCg9tYXRyeW9zaGthX2RpbXMYAyADKA0SGQoRdXNlX3Jlc2lkdWFsX3RleHQYBCABKAgSFwoPdHVyYm9xdWFudF9iaXRzGAUgASgNEhwKFHR1cmJvcXVhbnRfY2FsaWJyYXRlGAYgASgIIrkBChZRdWVyeVNwbGFkZVRhcmdldFByb3RvEhEKCXRhcmdldF9pZBgBIAEoCRINCgVtb2RlbBgCIAEoCRINCgV0b3BfaxgDIAEoDRINCgVmbG9vchgEIAEoAhITCgtpbXBhY3RfYml0cxgFIAEoDRIXCg9pbXBhY3RfY2xpcF9tYXgYBiABKAISFgoOZW1pdF90ZXJtX2tleXMYByABKAgSGQoRdXNlX3Jlc2lkdWFsX3RleHQYCCABKAgiigMKE0FuYWx5emVRdWVyeVJlcXVlc3QSDQoFcXVlcnkYASABKAkSLAoHb2Zmc2V0cxgCIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEhgKEGRlZmF1bHRfbGFuZ3VhZ2UYAyABKAkSGgoScmVmZXJlbmNlX2RhdGVfaXNvGAQgASgJEj8KDmZpZWxkX3Byb2ZpbGVzGAUgAygLMicudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5RmllbGRQcm9maWxlUHJvdG8SPwoPZ2xvYmFsX3N5bm9ueW1zGAYgAygLMiYudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5U3lub255bVJ1bGVQcm90bxI9Cg1kZW5zZV90YXJnZXRzGAcgAygLMiYudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5RGVuc2VUYXJnZXRQcm90bxI/Cg5zcGxhZGVfdGFyZ2V0cxgIIAMoCzInLnR1cmJvLnJlc3VsdC52MS5RdWVyeVNwbGFkZVRhcmdldFByb3RvIq4BChVRdWVyeU9yZGluYWxUZXJtUHJvdG8SDAoEdGVybRgBIAEoCRIPCgdvcmRpbmFsGAIgASgNEg8KB3Bvc19sZW4YAyABKA0SEgoKc3Bhbl9zdGFydBgEIAEoDRIQCghzcGFuX2VuZBgFIAEoDRIPCgdzdXJmYWNlGAYgASgJEhMKC2lzX3N0b3B3b3JkGAcgASgIEhkKEWNvdmVyZWRfYnlfZmlsdGVyGAggASgIIpsBChZRdWVyeVN5bm9ueW1NYXRjaFByb3RvEhUKDXN0YXJ0X29yZGluYWwYASABKA0SEwoLZW5kX29yZGluYWwYAiABKA0SDwoHcG9zX2xlbhgDIAEoDRISCgpzcGFuX3N0YXJ0GAQgASgNEhAKCHNwYW5fZW5kGAUgASgNEg8KB3N1cmZhY2UYBiABKAkSDQoFdGVybXMYByADKAkinAIKE1F1ZXJ5RmllbGRQbGFuUHJvdG8SDQoFZmllbGQYASABKAkSHAoUdG90YWxfdG9rZW5fb3JkaW5hbHMYAiABKA0SIQoZZW1wdHlfbm9ybWFsaXplZF9vcmRpbmFscxgDIAMoDRI6CgpibTI1X3Rlcm1zGAQgAygLMiYudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5T3JkaW5hbFRlcm1Qcm90bxI+Cg5yZXNpZHVhbF90ZXJtcxgFIAMoCzImLnR1cmJvLnJlc3VsdC52MS5RdWVyeU9yZGluYWxUZXJtUHJvdG8SOQoIc3lub255bXMYBiADKAsyJy50dXJiby5yZXN1bHQudjEuUXVlcnlTeW5vbnltTWF0Y2hQcm90byKIAgoYUXVlcnlUZW1wb3JhbEZpbHRlclByb3RvEiAKE3N0YXJ0X2Vwb2NoX3NlY29uZHMYASABKANIAIgBARIeChFlbmRfZXBvY2hfc2Vjb25kcxgCIAEoA0gBiAEBEhgKC2R1cmF0aW9uX21zGAMgASgDSAKIAQESEgoKdmFsdWVfdGV4dBgEIAEoCRIMCgRraW5kGAUgASgJEg0KBWdyYWluGAYgASgJEg4KBm9yaWdpbhgHIAEoCRIRCglhbWJpZ3VvdXMYCCABKAhCFgoUX3N0YXJ0X2Vwb2NoX3NlY29uZHNCFAoSX2VuZF9lcG9jaF9zZWNvbmRzQg4KDF9kdXJhdGlvbl9tcyLwAQoVUXVlcnlNb25leUZpbHRlclByb3RvEhAKCGN1cnJlbmN5GAEgASgJEhQKDGRlY2ltYWxfdGV4dBgCIAEoCRISCgphbW91bnRfZjY0GAMgASgBEgsKA3BlchgEIAEoCRIZCgxlY2JfY3VycmVuY3kYBSABKAlIAIgBARIdChBlY2JfZGVjaW1hbF90ZXh0GAYgASgJSAGIAQESGwoOZWNiX2Ftb3VudF9mNjQYByABKAFIAogBAUIPCg1fZWNiX2N1cnJlbmN5QhMKEV9lY2JfZGVjaW1hbF90ZXh0QhEKD19lY2JfYW1vdW50X2Y2NCKmAQoYUXVlcnlRdWFudGl0eUZpbHRlclByb3RvEhQKDHdyaXR0ZW5fdW5pdBgBIAEoCRIcChR3cml0dGVuX2RlY2ltYWxfdGV4dBgCIAEoCRIUCgxzaV9iYXNlX3VuaXQYAyABKAkSFgoOc2lfcGxhaW5fdmFsdWUYBCABKAkSFAoMc2lfdmFsdWVfZjY0GAUgASgBEhIKCmlzX3BlcmNlbnQYBiABKAgiowIKFVF1ZXJ5UGxhY2VGaWx0ZXJQcm90bxIOCgZzb3VyY2UYASABKAkSEQoJcmVjb3JkX2lkGAIgASgJEhYKDmNhbm9uaWNhbF9uYW1lGAMgASgJEhQKDGNvdW50cnlfY29kZRgEIAEoCRITCgtjb250YWlubWVudBgFIAMoCRISCgpzcGluZV9wYXRoGAYgASgJEhUKDWZlYXR1cmVfY2xhc3MYByABKAkSEAoIbGF0aXR1ZGUYCCABKAESEQoJbG9uZ2l0dWRlGAkgASgBEiwKBGJib3gYCiABKAsyHi50dXJiby5yZXN1bHQudjEuU2VhcmNoR2VvQmJveBISCgpwb3B1bGF0aW9uGAsgASgDEhIKCmNvbmZpZGVuY2UYDCABKAEiSQoYUXVlcnlHbG9zc2FyeUZpbHRlclByb3RvEgoKAmlkGAEgASgJEgwKBHRlcm0YAiABKAkSEwoLZW50cnlfaW5kZXgYAyABKA0itAEKFlF1ZXJ5RW50aXR5RmlsdGVyUHJvdG8SEwoLZW50aXR5X3R5cGUYASABKAkSDQoFc2NvcmUYAiABKAESEgoFa2JfaWQYAyABKAlIAIgBARIYCgtwcm92aWRlcl9pZBgEIAEoCUgBiAEBEhsKDmNhbm9uaWNhbF9uYW1lGAUgASgJSAKIAQFCCAoGX2tiX2lkQg4KDF9wcm92aWRlcl9pZEIRCg9fY2Fub25pY2FsX25hbWUiswQKGlF1ZXJ5U3RydWN0dXJlZEZpbHRlclByb3RvEhIKCnNwYW5fc3RhcnQYASABKA0SEAoIc3Bhbl9lbmQYAiABKA0SGAoQdmFsdWVfc3Bhbl9zdGFydBgDIAEoDRIWCg52YWx1ZV9zcGFuX2VuZBgEIAEoDRIPCgdzdXJmYWNlGAUgASgJEhIKCmNvbXBhcmlzb24YBiABKAkSEAoIbGF5ZXJfaWQYByABKAkSEQoJYW5ub3RhdG9yGAggASgJEj0KCHRlbXBvcmFsGAkgASgLMikudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5VGVtcG9yYWxGaWx0ZXJQcm90b0gAEjcKBW1vbmV5GAogASgLMiYudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5TW9uZXlGaWx0ZXJQcm90b0gAEj0KCHF1YW50aXR5GAsgASgLMikudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5UXVhbnRpdHlGaWx0ZXJQcm90b0gAEjcKBXBsYWNlGAwgASgLMiYudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5UGxhY2VGaWx0ZXJQcm90b0gAEj0KCGdsb3NzYXJ5GA0gASgLMikudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5R2xvc3NhcnlGaWx0ZXJQcm90b0gAEjkKBmVudGl0eRgOIAEoCzInLnR1cmJvLnJlc3VsdC52MS5RdWVyeUVudGl0eUZpbHRlclByb3RvSABCCQoHcGF5bG9hZCKlAQoVUXVlcnlWZWN0b3JTbGljZVByb3RvEgsKA2RpbRgBIAEoDRIMCgRkYXRhGAIgASgMEhAKCGludl9ub3JtGAMgASgCEg4KBnNoYTI1NhgEIAEoDBIXCg90dXJib3F1YW50X2JpdHMYBSABKA0SHAoUdHVyYm9xdWFudF9jYWxpYnJhdGUYBiABKAgSGAoQdHVyYm9xdWFudF9jb2RlcxgHIAEoDCLGAQoVUXVlcnlEZW5zZVJlc3VsdFByb3RvEhEKCXRhcmdldF9pZBgBIAEoCRIoCgVtb2RlbBgCIAEoCzIZLnR1cmJvLnJlc3VsdC52MS5Nb2RlbFJlZhI0CgRmdWxsGAMgASgLMiYudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5VmVjdG9yU2xpY2VQcm90bxI6CgptYXRyeW9zaGthGAQgAygLMiYudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5VmVjdG9yU2xpY2VQcm90byLJAgoWUXVlcnlTcGxhZGVSZXN1bHRQcm90bxIRCgl0YXJnZXRfaWQYASABKAkSKAoFbW9kZWwYAiABKAsyGS50dXJiby5yZXN1bHQudjEuTW9kZWxSZWYSDwoHdGVybV9pZBgDIAMoDRIOCgZ3ZWlnaHQYBCADKAISEAoIaGFzX3NwYW4YBSADKAgSEgoKc3Bhbl9zdGFydBgGIAMoDRIQCghzcGFuX2VuZBgHIAMoDRITCgtpbXBhY3RfYml0cxgIIAEoDRIOCgZpbXBhY3QYCSADKA0SFAoMaW1wYWN0X3NjYWxlGAogASgCEhcKD2ltcGFjdF9jbGlwX21heBgLIAEoAhIZChFsMV9yb3VuZGluZ19ib3VuZBgMIAEoARIXCg9kb3Rfc2xhY2tfYm91bmQYDSABKAESEQoJdGVybV9rZXlzGA4gAygJIs0DChRBbmFseXplUXVlcnlSZXNwb25zZRINCgVxdWVyeRgBIAEoCRIsCgdvZmZzZXRzGAIgASgOMhsudHVyYm8ucmVzdWx0LnYxLk9mZnNldE1vZGUSGQoRZGV0ZWN0ZWRfbGFuZ3VhZ2UYAyABKAkSFgoObGFuZ3VhZ2Vfc2NvcmUYBCABKAESNAoGZmllbGRzGAUgAygLMiQudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5RmllbGRQbGFuUHJvdG8SPAoHZmlsdGVycxgGIAMoCzIrLnR1cmJvLnJlc3VsdC52MS5RdWVyeVN0cnVjdHVyZWRGaWx0ZXJQcm90bxI+Cg5yZXNpZHVhbF90ZXJtcxgHIAMoCzImLnR1cmJvLnJlc3VsdC52MS5RdWVyeU9yZGluYWxUZXJtUHJvdG8SEQoJZnJlZV90ZXh0GAggASgJEj0KDWRlbnNlX3Jlc3VsdHMYCSADKAsyJi50dXJiby5yZXN1bHQudjEuUXVlcnlEZW5zZVJlc3VsdFByb3RvEj8KDnNwbGFkZV9yZXN1bHRzGAogAygLMicudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5U3BsYWRlUmVzdWx0UHJvdG8qYAoYUXVlcnlGaWVsZFRva2VuaXplclByb3RvEh4KGlFVRVJZX0ZJRUxEX1RPS0VOSVpFUl9XT1JEEAASJAogUVVFUllfRklFTERfVE9LRU5JWkVSX1dISVRFU1BBQ0UQASqCAQoSUXVlcnlUZXJtRm9ybVByb3RvEhgKFFFVRVJZX1RFUk1fRk9STV9TVEVNEAASGgoWUVVFUllfVEVSTV9GT1JNX0ZPTERFRBABEhsKF1FVRVJZX1RFUk1fRk9STV9TVVJGQUNFEAISGQoVUVVFUllfVEVSTV9GT1JNX0xFTU1BEANiBnByb3RvMw", [file_turbo_typed_annotations, file_turbo_search_projection]);
  }
});

// demo/web/src/gen/turbo_rerank_highlight_pb.ts
var file_turbo_rerank_highlight;
var init_turbo_rerank_highlight_pb = __esm({
  "demo/web/src/gen/turbo_rerank_highlight_pb.ts"() {
    "use strict";
    init_codegenv2();
    init_turbo_typed_annotations_pb();
    file_turbo_rerank_highlight = /* @__PURE__ */ fileDesc("Chx0dXJib19yZXJhbmtfaGlnaGxpZ2h0LnByb3RvEg90dXJiby5yZXN1bHQudjEiOAoUUmVyYW5rUGxhdHRTcGVjUHJvdG8SDQoFc2xvcGUYASABKAESEQoJaW50ZXJjZXB0GAIgASgBIjcKF1JlcmFua0lzb3RvbmljU3BlY1Byb3RvEg0KBXVwcGVyGAEgAygBEg0KBXZhbHVlGAIgAygBIvIBChpSZXJhbmtDYWxpYnJhdGlvblNwZWNQcm90bxIVCgt0ZW1wZXJhdHVyZRgBIAEoAUgAEjYKBXBsYXR0GAIgASgLMiUudHVyYm8ucmVzdWx0LnYxLlJlcmFua1BsYXR0U3BlY1Byb3RvSAASPAoIaXNvdG9uaWMYAyABKAsyKC50dXJiby5yZXN1bHQudjEuUmVyYW5rSXNvdG9uaWNTcGVjUHJvdG9IABIXCg10Y2FsX2FydGlmYWN0GAQgASgMSAASDgoGZG9tYWluGAUgASgJEhYKDmluZmVyZW5jZV9oYXNoGAYgASgEQgYKBGtpbmQiiAEKGVJlcmFua0NhbmRpZGF0ZUlucHV0UHJvdG8SDgoGZG9jX2lkGAEgASgJEgwKBHRleHQYAiABKAkSFQoNcGFyZW50X29mZnNldBgDIAEoBBIbChNzZW50ZW5jZV9zcGFuX3N0YXJ0GAQgAygNEhkKEXNlbnRlbmNlX3NwYW5fZW5kGAUgAygNIvgEChlSZXJhbmtBbmRIaWdobGlnaHRSZXF1ZXN0Eg0KBXF1ZXJ5GAEgASgJEhQKDHJlcmFua19tb2RlbBgCIAEoCRITCgtlbWJlZF9tb2RlbBgDIAEoCRIQCghxYV9tb2RlbBgEIAEoCRI+CgpjYW5kaWRhdGVzGAUgAygLMioudHVyYm8ucmVzdWx0LnYxLlJlcmFua0NhbmRpZGF0ZUlucHV0UHJvdG8SLAoHb2Zmc2V0cxgGIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEkAKC2NhbGlicmF0aW9uGAcgASgLMisudHVyYm8ucmVzdWx0LnYxLlJlcmFua0NhbGlicmF0aW9uU3BlY1Byb3RvEjwKDmhpZ2hsaWdodF9tb2RlGAggASgOMiQudHVyYm8ucmVzdWx0LnYxLlJlcmFua0hpZ2hsaWdodE1vZGUSFwoPaGlnaGxpZ2h0X3RvcF9rGAkgASgNEiIKGm1heF9zbmlwcGV0c19wZXJfY2FuZGlkYXRlGAogASgNEhAKCGxhbmd1YWdlGAsgASgJEhQKDHF1ZXJ5X3Rva2VucxgMIAEoDRISCgptYXhfdG9rZW5zGA0gASgNEg4KBnN0cmlkZRgOIAEoDRIZChFtYXhfYW5zd2VyX3Rva2VucxgPIAEoDRIeChFxYV9udWxsX3RocmVzaG9sZBgQIAEoAUgAiAEBEg0KBXRvcF9uGBEgASgNEiAKE2hpZ2hsaWdodF9taW5fc2NvcmUYEiABKAFIAYgBAUIUChJfcWFfbnVsbF90aHJlc2hvbGRCFgoUX2hpZ2hsaWdodF9taW5fc2NvcmUilgEKGlNlbWFudGljSGlnaGxpZ2h0U3BhblByb3RvEhIKCnNwYW5fc3RhcnQYASABKA0SEAoIc3Bhbl9lbmQYAiABKA0SGQoRcGFyZW50X3NwYW5fc3RhcnQYAyABKAQSFwoPcGFyZW50X3NwYW5fZW5kGAQgASgEEg0KBXNjb3JlGAUgASgBEg8KB3N1cmZhY2UYBiABKAkitwIKFlJlcmFua2VkQ2FuZGlkYXRlUHJvdG8SEwoLaW5wdXRfaW5kZXgYASABKA0SDgoGZG9jX2lkGAIgASgJEhEKCXJhd19sb2dpdBgDIAEoAhIeChZjYWxpYnJhdGVkX3Byb2JhYmlsaXR5GAQgASgBEh4KEWNvbmZvcm1hbF9wX3ZhbHVlGAUgASgBSACIAQESPwoKaGlnaGxpZ2h0cxgGIAMoCzIrLnR1cmJvLnJlc3VsdC52MS5TZW1hbnRpY0hpZ2hsaWdodFNwYW5Qcm90bxIUCgxxYV9hYnN0YWluZWQYByABKAgSIAoTcWFfbnVsbF9wcm9iYWJpbGl0eRgIIAEoAUgBiAEBQhQKEl9jb25mb3JtYWxfcF92YWx1ZUIWChRfcWFfbnVsbF9wcm9iYWJpbGl0eSKuAgoaUmVyYW5rQW5kSGlnaGxpZ2h0UmVzcG9uc2USDQoFcXVlcnkYASABKAkSLwoMcmVyYW5rX21vZGVsGAIgASgLMhkudHVyYm8ucmVzdWx0LnYxLk1vZGVsUmVmEjcKD2hpZ2hsaWdodF9tb2RlbBgDIAEoCzIZLnR1cmJvLnJlc3VsdC52MS5Nb2RlbFJlZkgAiAEBEiwKB29mZnNldHMYBCABKA4yGy50dXJiby5yZXN1bHQudjEuT2Zmc2V0TW9kZRI4CgdyZXN1bHRzGAUgAygLMicudHVyYm8ucmVzdWx0LnYxLlJlcmFua2VkQ2FuZGlkYXRlUHJvdG8SGwoTcmVyYW5rX2lucHV0X3Rva2VucxgGIAEoBEISChBfaGlnaGxpZ2h0X21vZGVsKs4BChNSZXJhbmtIaWdobGlnaHRNb2RlEh4KGlJFUkFOS19ISUdITElHSFRfTU9ERV9BVVRPEAASKAokUkVSQU5LX0hJR0hMSUdIVF9NT0RFX1NVQldPUkRfTUFYU0lNEAESJAogUkVSQU5LX0hJR0hMSUdIVF9NT0RFX1JBTkdFX1BPT0wQAhInCiNSRVJBTktfSElHSExJR0hUX01PREVfRVhUUkFDVElWRV9RQRADEh4KGlJFUkFOS19ISUdITElHSFRfTU9ERV9OT05FEARiBnByb3RvMw", [file_turbo_typed_annotations]);
  }
});

// demo/web/src/gen/turbo_pii_policy_pb.ts
var file_turbo_pii_policy;
var init_turbo_pii_policy_pb = __esm({
  "demo/web/src/gen/turbo_pii_policy_pb.ts"() {
    "use strict";
    init_codegenv2();
    init_turbo_typed_annotations_pb();
    file_turbo_pii_policy = /* @__PURE__ */ fileDesc("ChZ0dXJib19waWlfcG9saWN5LnByb3RvEg90dXJiby5yZXN1bHQudjEi8wIKD1JlZGFjdGlvblBvbGljeRIKCgJpZBgBIAEoCRIQCghyZXZpc2lvbhgCIAEoBBIUCgxjdXN0b21fa2luZHMYAyADKAkSMAoKa2luZF9ydWxlcxgEIAMoCzIcLnR1cmJvLnJlc3VsdC52MS5QaWlLaW5kUnVsZRI9ChBkZWZhdWx0X3N0cmF0ZWd5GAUgASgLMiMudHVyYm8ucmVzdWx0LnYxLlBpaURlZmF1bHRTdHJhdGVneRIsCgVhbGxvdxgGIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5QaWlBbGxvd0xpc3QSKgoEZGVueRgHIAMoCzIcLnR1cmJvLnJlc3VsdC52MS5QaWlEZW55TGlzdBJAChJjdXN0b21faWRlbnRpZmllcnMYCCADKAsyJC50dXJiby5yZXN1bHQudjEuUGlpQ3VzdG9tSWRlbnRpZmllchIfChdyZWRhY3RfYW5kX2ZsYWdfdW5rbm93bhgJIAEoCCLMAgoLUGlpS2luZFJ1bGUSDwoHcnVsZV9pZBgBIAEoCRIpCgRraW5kGAIgASgLMhsudHVyYm8ucmVzdWx0LnYxLlBpaUtpbmRSZWYSLAoFc3RhdGUYAyABKA4yHS50dXJiby5yZXN1bHQudjEuUGlpUnVsZVN0YXRlEjUKCnN0cmF0ZWdpZXMYBCADKAsyIS50dXJiby5yZXN1bHQudjEuUGlpU3RyYXRlZ3lFbnRyeRIsCgVhbGxvdxgFIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5QaWlBbGxvd0xpc3QSMQoGbGFiZWxzGAYgASgLMiEudHVyYm8ucmVzdWx0LnYxLlBpaUxhYmVsT3ZlcnJpZGUSOwoPcmVsZWFzZV9jZWlsaW5nGAcgASgLMiIudHVyYm8ucmVzdWx0LnYxLlBpaVJlbGVhc2VDZWlsaW5nIkEKEVBpaVJlbGVhc2VDZWlsaW5nEiwKBWZvcm1zGAEgAygOMh0udHVyYm8ucmVzdWx0LnYxLlBpaVZhbHVlRm9ybSJ5ChBQaWlMYWJlbE92ZXJyaWRlEjkKC3JlcXVpcmVtZW50GAEgASgOMiQudHVyYm8ucmVzdWx0LnYxLlBpaUxhYmVsUmVxdWlyZW1lbnQSFAoMd2luZG93X3dvcmRzGAIgASgNEhQKDGV4dHJhX2xhYmVscxgDIAMoCSJ+ChBQaWlTdHJhdGVneUVudHJ5EjMKBHdoZW4YASADKAsyJS50dXJiby5yZXN1bHQudjEuUGlpU3RyYXRlZ3lDb25kaXRpb24SNQoIc3RyYXRlZ3kYAiABKAsyIy50dXJiby5yZXN1bHQudjEuUGlpUmV3cml0ZVN0cmF0ZWd5IqMCChRQaWlTdHJhdGVneUNvbmRpdGlvbhJGCg9jaGVja3N1bV9wYXNzZWQYASABKAsyKy50dXJiby5yZXN1bHQudjEuUGlpQ2hlY2tzdW1QYXNzZWRDb25kaXRpb25IABJCCg1sYWJlbF9wcmVzZW50GAIgASgLMikudHVyYm8ucmVzdWx0LnYxLlBpaUxhYmVsUHJlc2VudENvbmRpdGlvbkgAEjkKCGRldGVjdG9yGAMgASgLMiUudHVyYm8ucmVzdWx0LnYxLlBpaURldGVjdG9yQ29uZGl0aW9uSAASPAoOc2NvcmVfYXRfbGVhc3QYBCABKAsyIi50dXJiby5yZXN1bHQudjEuUGlpU2NvcmVDb25kaXRpb25IAEIGCgR0ZXN0IlcKGlBpaUNoZWNrc3VtUGFzc2VkQ29uZGl0aW9uEjkKCmFsZ29yaXRobXMYASADKA4yJS50dXJiby5yZXN1bHQudjEuUGlpQ2hlY2tzdW1BbGdvcml0aG0iGgoYUGlpTGFiZWxQcmVzZW50Q29uZGl0aW9uIjMKFFBpaURldGVjdG9yQ29uZGl0aW9uEgoKAmlkGAEgASgJEg8KB3ZlcnNpb24YAiABKAkiYQoRUGlpU2NvcmVDb25kaXRpb24SKwoEa2luZBgBIAEoDjIdLnR1cmJvLnJlc3VsdC52MS5QaWlTY29yZUtpbmQSCwoDbWluGAIgASgCEhIKCmNhbGlicmF0ZWQYAyABKAgi+gYKElBpaVJld3JpdGVTdHJhdGVneRIwCgRtYXNrGAEgASgLMiAudHVyYm8ucmVzdWx0LnYxLlBpaU1hc2tTdHJhdGVneUgAEjQKBmZvcm1hdBgCIAEoCzIiLnR1cmJvLnJlc3VsdC52MS5QaWlGb3JtYXRTdHJhdGVneUgAEi4KA21hcBgDIAEoCzIfLnR1cmJvLnJlc3VsdC52MS5QaWlNYXBTdHJhdGVneUgAEjgKCHRydW5jYXRlGAQgASgLMiQudHVyYm8ucmVzdWx0LnYxLlBpaVRydW5jYXRlU3RyYXRlZ3lIABIzCgZsYXN0X24YBSABKAsyIS50dXJiby5yZXN1bHQudjEuUGlpTGFzdE5TdHJhdGVneUgAEjwKCmFiYnJldmlhdGUYBiABKAsyJi50dXJiby5yZXN1bHQudjEuUGlpQWJicmV2aWF0ZVN0cmF0ZWd5SAASPQoLa2V5ZWRfdG9rZW4YByABKAsyJi50dXJiby5yZXN1bHQudjEuUGlpS2V5ZWRUb2tlblN0cmF0ZWd5SAASNAoGc2hhMjU2GAggASgLMiIudHVyYm8ucmVzdWx0LnYxLlBpaVNoYTI1NlN0cmF0ZWd5SAASOQoLc3RhdGljX3RleHQYCSABKAsyIi50dXJiby5yZXN1bHQudjEuUGlpU3RhdGljU3RyYXRlZ3lIABI6Cglwc2V1ZG9ueW0YCiABKAsyJS50dXJiby5yZXN1bHQudjEuUGlpUHNldWRvbnltU3RyYXRlZ3lIABJECg96aXBfc2FmZV9oYXJib3IYCyABKAsyKS50dXJiby5yZXN1bHQudjEuUGlpWmlwU2FmZUhhcmJvclN0cmF0ZWd5SAASRAoPYWdlX3NhZmVfaGFyYm9yGAwgASgLMikudHVyYm8ucmVzdWx0LnYxLlBpaUFnZVNhZmVIYXJib3JTdHJhdGVneUgAEjAKBGRhdGUYDSABKAsyIC50dXJiby5yZXN1bHQudjEuUGlpRGF0ZVN0cmF0ZWd5SAASOQoLYWVzXzI1Nl9nY20YDiABKAsyIi50dXJiby5yZXN1bHQudjEuUGlpQWVzR2NtU3RyYXRlZ3lIABIuCgNmZjEYDyABKAsyHy50dXJiby5yZXN1bHQudjEuUGlpRmYxU3RyYXRlZ3lIAEIKCghzdHJhdGVneSKRAQoSUGlpRGVmYXVsdFN0cmF0ZWd5EjAKBG1hc2sYASABKAsyIC50dXJiby5yZXN1bHQudjEuUGlpTWFza1N0cmF0ZWd5SAASPQoLa2V5ZWRfdG9rZW4YAiABKAsyJi50dXJiby5yZXN1bHQudjEuUGlpS2V5ZWRUb2tlblN0cmF0ZWd5SABCCgoIc3RyYXRlZ3kiOQoPUGlpTWFza1N0cmF0ZWd5EhEKCW1hc2tfY2hhchgBIAEoCRITCgtrZWVwX2Zvcm1hdBgCIAEoCCIlChFQaWlGb3JtYXRTdHJhdGVneRIQCgh0ZW1wbGF0ZRgBIAEoCSJ4ChNQaWlUcnVuY2F0ZVN0cmF0ZWd5EioKBHNpZGUYASABKA4yHC50dXJiby5yZXN1bHQudjEuUGlpS2VlcFNpZGUSDQoFY291bnQYAiABKA0SEQoJbWFza19jaGFyGAMgASgJEhMKC2tlZXBfZm9ybWF0GAQgASgIIkkKEFBpaUxhc3ROU3RyYXRlZ3kSDQoFY291bnQYASABKA0SEQoJbWFza19jaGFyGAIgASgJEhMKC2tlZXBfZm9ybWF0GAMgASgIIm0KFVBpaUFiYnJldmlhdGVTdHJhdGVneRIRCglzZXBhcmF0b3IYASABKAkSEAoIdHJhaWxpbmcYAiABKAkSGAoQcHJlc2VydmVfaHlwaGVucxgDIAEoCBIVCg1wcmVzZXJ2ZV9jYXNlGAQgASgIIkoKGFBpaVppcFNhZmVIYXJib3JTdHJhdGVneRIRCgltYXNrX2NoYXIYASABKAkSGwoTcmVzdHJpY3RlZF9wcmVmaXhlcxgCIAMoCSItChhQaWlBZ2VTYWZlSGFyYm9yU3RyYXRlZ3kSEQoJbWFza19jaGFyGAEgASgJIvsBCg9QaWlEYXRlU3RyYXRlZ3kSLAoEeWVhchgBIAEoCzIcLnR1cmJvLnJlc3VsdC52MS5QaWlEYXRlWWVhckgAEi4KBXNoaWZ0GAIgASgLMh0udHVyYm8ucmVzdWx0LnYxLlBpaURhdGVTaGlmdEgAEjQKCHJlbGF0aXZlGAMgASgLMiAudHVyYm8ucmVzdWx0LnYxLlBpaURhdGVSZWxhdGl2ZUgAEjkKC3NhZmVfaGFyYm9yGAUgASgLMiIudHVyYm8ucmVzdWx0LnYxLlBpaURhdGVTYWZlSGFyYm9ySAASEQoJbWFza19jaGFyGAQgASgJQgYKBG1vZGUiDQoLUGlpRGF0ZVllYXIijQEKDFBpaURhdGVTaGlmdBINCgV5ZWFycxgBIAEoBRIOCgZtb250aHMYAiABKAUSDAoEZGF5cxgDIAEoBRItCgNrZXkYBCABKAsyIC50dXJiby5yZXN1bHQudjEuUGlpUG9saWN5S2V5UmVmEhAKCG1heF9kYXlzGAUgASgNEg8KB2NvbnRleHQYBiABKAkiJAoPUGlpRGF0ZVJlbGF0aXZlEhEKCXJlZmVyZW5jZRgBIAEoCSImChFQaWlEYXRlU2FmZUhhcmJvchIRCglyZWZlcmVuY2UYASABKAkiUwoRUGlpQWVzR2NtU3RyYXRlZ3kSLQoDa2V5GAEgASgLMiAudHVyYm8ucmVzdWx0LnYxLlBpaVBvbGljeUtleVJlZhIPCgdjb250ZXh0GAIgASgJIoEBCg5QaWlGZjFTdHJhdGVneRItCgNrZXkYASABKAsyIC50dXJiby5yZXN1bHQudjEuUGlpUG9saWN5S2V5UmVmEjEKCGFscGhhYmV0GAIgASgOMh8udHVyYm8ucmVzdWx0LnYxLlBpaUZmMUFscGhhYmV0Eg0KBXR3ZWFrGAMgASgJIi4KD1BpaVBvbGljeUtleVJlZhIKCgJpZBgBIAEoCRIPCgd2ZXJzaW9uGAIgASgNIlYKFVBpaUtleWVkVG9rZW5TdHJhdGVneRItCgNrZXkYASABKAsyIC50dXJiby5yZXN1bHQudjEuUGlpUG9saWN5S2V5UmVmEg4KBmxlbmd0aBgCIAEoDSJIChFQaWlTaGEyNTZTdHJhdGVneRIOCgZsZW5ndGgYASABKA0SEwoLa2luZF9wcmVmaXgYAiABKAgSDgoGcHJlZml4GAMgASgJIigKEVBpaVN0YXRpY1N0cmF0ZWd5EhMKC3JlcGxhY2VtZW50GAEgASgJIjYKFFBpaVBzZXVkb255bVN0cmF0ZWd5Eg4KBnByZWZpeBgBIAEoCRIOCgZzdWZmaXgYAiABKAkigwIKDlBpaU1hcFN0cmF0ZWd5EjEKB2VudHJpZXMYASABKAsyHi50dXJiby5yZXN1bHQudjEuUGlpTWFwRW50cmllc0gAEjcKCmRpY3Rpb25hcnkYAiABKAsyIS50dXJiby5yZXN1bHQudjEuUGlpRGljdGlvbmFyeVJlZkgAEhYKDmNhc2Vfc2Vuc2l0aXZlGAMgASgIEi0KBnRhcmdldBgEIAEoDjIdLnR1cmJvLnJlc3VsdC52MS5QaWlNYXBUYXJnZXQSNQoIZmFsbGJhY2sYBSABKAsyIy50dXJiby5yZXN1bHQudjEuUGlpUmV3cml0ZVN0cmF0ZWd5QgcKBXRhYmxlIn0KDVBpaU1hcEVudHJpZXMSPAoHZW50cmllcxgBIAMoCzIrLnR1cmJvLnJlc3VsdC52MS5QaWlNYXBFbnRyaWVzLkVudHJpZXNFbnRyeRouCgxFbnRyaWVzRW50cnkSCwoDa2V5GAEgASgJEg0KBXZhbHVlGAIgASgJOgI4ASI3ChBQaWlEaWN0aW9uYXJ5UmVmEhMKC2FydGlmYWN0X2lkGAEgASgJEg4KBnNoYTI1NhgCIAEoCSJ+Cg1QaWlUZXJtU291cmNlEioKBXRlcm1zGAEgASgLMhkudHVyYm8ucmVzdWx0LnYxLlBpaVRlcm1zSAASNwoKZGljdGlvbmFyeRgCIAEoCzIhLnR1cmJvLnJlc3VsdC52MS5QaWlEaWN0aW9uYXJ5UmVmSABCCAoGc291cmNlIhkKCFBpaVRlcm1zEg0KBXRlcm1zGAEgAygJIm0KD1BpaUFsbG93UGF0dGVybhIxCgZzeW50YXgYASABKA4yIS50dXJiby5yZXN1bHQudjEuUGlpUGF0dGVyblN5bnRheBIPCgdwYXR0ZXJuGAIgASgJEhYKDmNhc2Vfc2Vuc2l0aXZlGAMgASgIIokBCgxQaWlBbGxvd0xpc3QSLQoFdGVybXMYASADKAsyHi50dXJiby5yZXN1bHQudjEuUGlpVGVybVNvdXJjZRIWCg5jYXNlX3NlbnNpdGl2ZRgCIAEoCBIyCghwYXR0ZXJucxgDIAMoCzIgLnR1cmJvLnJlc3VsdC52MS5QaWlBbGxvd1BhdHRlcm4ivQEKC1BpaURlbnlMaXN0Eg8KB3J1bGVfaWQYASABKAkSKQoEa2luZBgCIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5QaWlLaW5kUmVmEi0KBXRlcm1zGAMgASgLMh4udHVyYm8ucmVzdWx0LnYxLlBpaVRlcm1Tb3VyY2USFgoOY2FzZV9zZW5zaXRpdmUYBCABKAgSEQoJbWF4X2VkaXRzGAUgASgNEhgKEGNhcGl0YWxpemVkX29ubHkYBiABKAgieAoTUGlpQ3VzdG9tSWRlbnRpZmllchIPCgdydWxlX2lkGAEgASgJEikKBGtpbmQYAiABKAsyGy50dXJiby5yZXN1bHQudjEuUGlpS2luZFJlZhINCgVzaGFwZRgDIAEoCRIWCg5jYXNlX3NlbnNpdGl2ZRgEIAEoCCJ2ChVQaWlSZWRhY3Rpb25TZWxlY3Rpb24SMgoGaW5saW5lGAEgASgLMiAudHVyYm8ucmVzdWx0LnYxLlJlZGFjdGlvblBvbGljeUgAEg4KBG5hbWUYAiABKAlIABIPCgdkcnlfcnVuGAMgASgIQggKBnBvbGljeSpnCgxQaWlSdWxlU3RhdGUSHgoaUElJX1JVTEVfU1RBVEVfVU5TUEVDSUZJRUQQABIaChZQSUlfUlVMRV9TVEFURV9FTkFCTEVEEAESGwoXUElJX1JVTEVfU1RBVEVfRElTQUJMRUQQAiqiAQoTUGlpTGFiZWxSZXF1aXJlbWVudBIlCiFQSUlfTEFCRUxfUkVRVUlSRU1FTlRfVU5TUEVDSUZJRUQQABIeChpQSUlfTEFCRUxfUkVRVUlSRU1FTlRfTk9ORRABEiIKHlBJSV9MQUJFTF9SRVFVSVJFTUVOVF9SRVFVSVJFRBACEiAKHFBJSV9MQUJFTF9SRVFVSVJFTUVOVF9CT09TVFMQAypcCgtQaWlLZWVwU2lkZRIdChlQSUlfS0VFUF9TSURFX1VOU1BFQ0lGSUVEEAASFwoTUElJX0tFRVBfU0lERV9TVEFSVBABEhUKEVBJSV9LRUVQX1NJREVfRU5EEAIqmwEKDlBpaUZmMUFscGhhYmV0EiAKHFBJSV9GRjFfQUxQSEFCRVRfVU5TUEVDSUZJRUQQABIbChdQSUlfRkYxX0FMUEhBQkVUX0RJR0lUUxABEicKI1BJSV9GRjFfQUxQSEFCRVRfVVBQRVJfQUxQSEFOVU1FUklDEAISIQodUElJX0ZGMV9BTFBIQUJFVF9BTFBIQU5VTUVSSUMQAyqTAQoMUGlpTWFwVGFyZ2V0Eh4KGlBJSV9NQVBfVEFSR0VUX1VOU1BFQ0lGSUVEEAASKAokUElJX01BUF9UQVJHRVRfTk9STUFMSVpFRF9PUl9TVVJGQUNFEAESHQoZUElJX01BUF9UQVJHRVRfTk9STUFMSVpFRBACEhoKFlBJSV9NQVBfVEFSR0VUX1NVUkZBQ0UQAypxChBQaWlQYXR0ZXJuU3ludGF4EiIKHlBJSV9QQVRURVJOX1NZTlRBWF9VTlNQRUNJRklFRBAAEhwKGFBJSV9QQVRURVJOX1NZTlRBWF9TSEFQRRABEhsKF1BJSV9QQVRURVJOX1NZTlRBWF9HTE9CEAJiBnByb3RvMw", [file_turbo_typed_annotations]);
  }
});

// demo/web/src/gen/turbo_analysis_pb.ts
var file_turbo_analysis, AnalyzePipelineRequestSchema, AnalysisService;
var init_turbo_analysis_pb = __esm({
  "demo/web/src/gen/turbo_analysis_pb.ts"() {
    "use strict";
    init_codegenv2();
    init_turbo_typed_annotations_pb();
    init_turbo_search_projection_pb();
    init_turbo_analyze_query_pb();
    init_turbo_rerank_highlight_pb();
    init_turbo_pii_policy_pb();
    file_turbo_analysis = /* @__PURE__ */ fileDesc("ChR0dXJib19hbmFseXNpcy5wcm90bxIPdHVyYm8ucmVzdWx0LnYxIhUKE0NhcGFiaWxpdGllc1JlcXVlc3QitQMKFENhcGFiaWxpdGllc1Jlc3BvbnNlEjQKB2J1bmRsZXMYASADKAsyIy50dXJiby5yZXN1bHQudjEuQnVuZGxlQ2FwYWJpbGl0aWVzEi0KBmxpbWl0cxgCIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5SZXN1bHRMaW1pdHMSLQoGc2VydmVyGAMgASgLMh0udHVyYm8ucmVzdWx0LnYxLlNlcnZlckxpbWl0cxI2Cghwcm9maWxlcxgEIAMoCzIkLnR1cmJvLnJlc3VsdC52MS5Qcm9maWxlQ2FwYWJpbGl0aWVzEjoKEHJ1bnRpbWVfd2FybmluZ3MYBSADKAsyIC50dXJiby5yZXN1bHQudjEuUnVudGltZUxvZ0VudHJ5EiAKGHJ1bnRpbWVfd2FybmluZ3NfZHJvcHBlZBgGIAEoBBIPCgdtZXRob2RzGAcgAygJEjAKB2RldmljZXMYCCADKAsyHy50dXJiby5yZXN1bHQudjEuRGV0ZWN0ZWREZXZpY2USMAoIYmFja2VuZHMYCSADKAsyHi50dXJiby5yZXN1bHQudjEuQmFja2VuZFN0YXR1cyJTCg9SdW50aW1lTG9nRW50cnkSLwoFbGV2ZWwYASABKA4yIC50dXJiby5yZXN1bHQudjEuUnVudGltZUxvZ0xldmVsEg8KB21lc3NhZ2UYAiABKAkibQoTUHJvZmlsZUNhcGFiaWxpdGllcxIMCgRuYW1lGAEgASgJEg8KB3ZlcnNpb24YAiABKAkSDQoFc3RlcHMYAyADKAkSDgoGbGF5ZXJzGAQgAygJEhgKEHJlcXVpcmVkX2J1bmRsZXMYBSADKAkieAoMU2VydmVyTGltaXRzEh4KFm1heF9zZXNzaW9uc19wZXJfbW9kZWwYASABKA0SGQoRbWF4X2xvYWRlZF9tb2RlbHMYAiABKA0SLQoGc3RyZWFtGAMgASgLMh0udHVyYm8ucmVzdWx0LnYxLlN0cmVhbUxpbWl0cyKABAoSQnVuZGxlQ2FwYWJpbGl0aWVzEgwKBG5hbWUYASABKAkSKAoFbW9kZWwYAiABKAsyGS50dXJiby5yZXN1bHQudjEuTW9kZWxSZWYSDAoEdGFzaxgDIAEoCRINCgVyb2xlcxgEIAMoCRIOCgZ3aWR0aHMYBSADKA0SFQoNY29udGV4dF9saW1pdBgGIAEoDRITCgtiYXRjaF9saW1pdBgHIAEoDRItCgZzY2hlbWEYCCABKAsyHS50dXJiby5yZXN1bHQudjEuU2NoZW1hTGltaXRzEhIKCmhlYWRfc3RlcHMYCSADKAkSOwoKdm9jYWJ1bGFyeRgKIAEoCzIiLnR1cmJvLnJlc3VsdC52MS5Wb2NhYnVsYXJ5QmluZGluZ0gAiAEBEjMKCWV4ZWN1dGlvbhgLIAEoCzIgLnR1cmJvLnJlc3VsdC52MS5CdW5kbGVFeGVjdXRpb24SFgoOdHJ1bmNhdGVfbGltaXQYDCABKA0SGQoRY2hlY2twb2ludF9zaGEyNTYYDSABKAkSHgoRc3BhcnNlX2VtYmVkZGluZ3MYDiABKAhIAYgBARIsCgZzb3VyY2UYDyABKAsyHC50dXJiby5yZXN1bHQudjEuTW9kZWxTb3VyY2VCDQoLX3ZvY2FidWxhcnlCFAoSX3NwYXJzZV9lbWJlZGRpbmdzIjwKFVZvY2FidWxhcnlBcnRpZmFjdFJlZhITCgthcnRpZmFjdF9pZBgBIAEoCRIOCgZzaGEyNTYYAiABKAkirQEKEVZvY2FidWxhcnlCaW5kaW5nEj4KCXN0b3B3b3JkcxgBIAEoCzImLnR1cmJvLnJlc3VsdC52MS5Wb2NhYnVsYXJ5QXJ0aWZhY3RSZWZIAIgBARI9CghnbG9zc2FyeRgCIAEoCzImLnR1cmJvLnJlc3VsdC52MS5Wb2NhYnVsYXJ5QXJ0aWZhY3RSZWZIAYgBAUIMCgpfc3RvcHdvcmRzQgsKCV9nbG9zc2FyeSKiAgoMU2NoZW1hTGltaXRzEhgKEG1heF9lbnRpdHlfdHlwZXMYASABKA0SIAoYbWF4X2NsYXNzaWZpY2F0aW9uX3Rhc2tzGAUgASgNEhsKE21heF9sYWJlbHNfcGVyX3Rhc2sYBiABKA0SFgoObWF4X3N0cnVjdHVyZXMYByABKA0SIAoYbWF4X2ZpZWxkc19wZXJfc3RydWN0dXJlGAggASgNEhYKDm1heF90ZXh0X2J5dGVzGAkgASgNEhsKE21heF9wcm9tcHRfc3Vid29yZHMYCiABKA0SEQoJbWF4X3dvcmRzGAsgASgNSgQIAhADSgQIAxAESgQIBBAFUg5tYXhfbGFiZWxfc2V0c1IKbWF4X2ZpZWxkc1IJbWF4X2RlcHRoItoCCgxSZXN1bHRMaW1pdHMSGgoSbWF4X3NwYXJzZV9lbnRyaWVzGAEgASgEEh4KFm1heF9zcGFyc2Vfb2NjdXJyZW5jZXMYAiABKAQSHgoWbWF4X3Rva2VuX3ZlY3Rvcl9ieXRlcxgDIAEoBBIYChBtYXhfcmVyYW5rX2l0ZW1zGAQgASgEEhMKC21heF9hbnN3ZXJzGAUgASgEEhwKFG1heF9hbnN3ZXJfZnJhZ21lbnRzGAYgASgEEhMKC21heF93aW5kb3dzGAcgASgEEhIKCm1heF9jaHVua3MYCCABKAQSEgoKbWF4X2xldmVscxgJIAEoBBIVCg1tYXhfZnJhZ21lbnRzGAogASgEEhcKD21heF9ncmFwaF9ieXRlcxgLIAEoBBIZChFtYXhfcmVjb3JkX3ZhbHVlcxgMIAEoBBIZChFtYXhfbWFwcGluZ19lZGl0cxgNIAEoBCLbAgoRTG9hZEJ1bmRsZVJlcXVlc3QSDAoEbmFtZRgBIAEoCRIOCgZidW5kbGUYAiABKAkSDgoGZGV2aWNlGAMgASgNEhAKCHNlc3Npb25zGAQgASgNEhEKCXByZWNpc2lvbhgFIAEoDRIRCgltYXhfYmF0Y2gYBiABKA0SDwoHbWF4X3NlcRgHIAEoDRIVCg1zZWxlY3RfZGV2aWNlGAsgASgIEjUKC2RldmljZV9uYW1lGA4gASgLMhsudHVyYm8ucmVzdWx0LnYxLkRldmljZU5hbWVIAIgBARIMCgR1c2VyGAwgASgJEjsKCnZvY2FidWxhcnkYDSABKAsyIi50dXJiby5yZXN1bHQudjEuVm9jYWJ1bGFyeUJpbmRpbmdIAYgBARIXCg9hY2NlcHRfbGljZW5jZXMYDyADKAlCDgoMX2RldmljZV9uYW1lQg0KC192b2NhYnVsYXJ5IrACCg9CdW5kbGVFeGVjdXRpb24SLwoHYmFja2VuZBgBIAEoDjIeLnR1cmJvLnJlc3VsdC52MS5EZXZpY2VCYWNrZW5kEikKBGtpbmQYAiABKA4yGy50dXJiby5yZXN1bHQudjEuRGV2aWNlS2luZBITCgtkZXZpY2VfbmFtZRgDIAEoCRIPCgdvcmRpbmFsGAQgASgNEi0KDWNvbXB1dGVfZHR5cGUYBSABKA4yFi50dXJiby5yZXN1bHQudjEuRHR5cGUSLQoJcHJlY2lzaW9uGAYgASgOMhoudHVyYm8ucmVzdWx0LnYxLlByZWNpc2lvbhIzCgVwYXJ0cxgHIAEoCzIfLnR1cmJvLnJlc3VsdC52MS5FeGVjdXRpb25QYXJ0c0gAiAEBQggKBl9wYXJ0cyKtAQoORXhlY3V0aW9uUGFydHMSLAoHZW5jb2RlchgBIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5EZXZpY2VOYW1lEjMKCXJlY3VycmVudBgCIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5EZXZpY2VOYW1lSACIAQESKgoFaGVhZHMYAyABKAsyGy50dXJiby5yZXN1bHQudjEuRGV2aWNlTmFtZUIMCgpfcmVjdXJyZW50Ik4KCkRldmljZU5hbWUSLwoHYmFja2VuZBgBIAEoDjIeLnR1cmJvLnJlc3VsdC52MS5EZXZpY2VCYWNrZW5kEg8KB29yZGluYWwYAiABKA0ixgEKDkRldGVjdGVkRGV2aWNlEi8KB2JhY2tlbmQYASABKA4yHi50dXJiby5yZXN1bHQudjEuRGV2aWNlQmFja2VuZBIpCgRraW5kGAIgASgOMhsudHVyYm8ucmVzdWx0LnYxLkRldmljZUtpbmQSEwoLZGV2aWNlX25hbWUYAyABKAkSDwoHb3JkaW5hbBgEIAEoDRIMCgRhcmNoGAUgASgJEg4KBnZlbmRvchgGIAEoCRIUCgxtZW1vcnlfdG90YWwYByABKAQieAoNQmFja2VuZFN0YXR1cxIvCgdiYWNrZW5kGAEgASgOMh4udHVyYm8ucmVzdWx0LnYxLkRldmljZUJhY2tlbmQSDgoGbGlua2VkGAIgASgIEg8KB2RldmljZXMYAyABKA0SFQoNcHJvYmVfZmFpbHVyZRgEIAEoCSJPChJMb2FkQnVuZGxlUmVzcG9uc2USOQoMY2FwYWJpbGl0aWVzGAEgASgLMiMudHVyYm8ucmVzdWx0LnYxLkJ1bmRsZUNhcGFiaWxpdGllcyIjChNVbmxvYWRCdW5kbGVSZXF1ZXN0EgwKBG5hbWUYASABKAkiFgoUVW5sb2FkQnVuZGxlUmVzcG9uc2UiFQoTUmVsb2FkQ29uZmlnUmVxdWVzdCJtChRSZWxvYWRDb25maWdSZXNwb25zZRINCgVhZGRlZBgBIAMoCRIQCghyZXBsYWNlZBgCIAMoCRIPCgdyZW1vdmVkGAMgAygJEhEKCXVuY2hhbmdlZBgEIAMoCRIQCghwcm9maWxlcxgFIAMoCSK1AwoRU3BhcnNlVGVybXNSZXN1bHQSKAoFbW9kZWwYASABKAsyGS50dXJiby5yZXN1bHQudjEuTW9kZWxSZWYSCwoDcm93GAIgAygNEgwKBHRlcm0YAyADKA0SDgoGd2VpZ2h0GAQgAygCEhAKCGhhc19zcGFuGAUgAygIEhIKCnNwYW5fc3RhcnQYBiADKA0SEAoIc3Bhbl9lbmQYByADKA0SEQoJb2NjX3N0YXJ0GAggAygNEg8KB29jY19lbmQYCSADKA0SDgoGb2NjX2F0GAogAygNEgwKBHRleHQYCyABKAkSLAoHb2Zmc2V0cxgMIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEg4KBmltcGFjdBgNIAMoDRITCgtpbXBhY3RfYml0cxgOIAEoDRIUCgxpbXBhY3Rfc2NhbGUYDyABKAISFAoMaW1wYWN0X3dfbWF4GBAgASgCEiAKGGltcGFjdF9sMV9yb3VuZGluZ19ib3VuZBgRIAEoAhIeChZpbXBhY3RfZG90X2Vycm9yX2JvdW5kGBIgASgCEhAKCHRlcm1fa2V5GBMgAygJItwBChJUb2tlblZlY3RvcnNSZXN1bHQSKAoFbW9kZWwYASABKAsyGS50dXJiby5yZXN1bHQudjEuTW9kZWxSZWYSCwoDZGltGAIgASgNEgwKBGRhdGEYAyABKAwSDQoFZW1wdHkYBCADKA0SDAoEdmlldxgHIAEoDRIUCgx3aW5kb3dfc3RhcnQYBSADKA0SEgoKd2luZG93X2VuZBgGIAMoDRIMCgR0ZXh0GAggASgJEiwKB29mZnNldHMYCSABKA4yGy50dXJiby5yZXN1bHQudjEuT2Zmc2V0TW9kZSKxAQoSUmVyYW5rU2NvcmVzUmVzdWx0EigKBW1vZGVsGAEgASgLMhkudHVyYm8ucmVzdWx0LnYxLk1vZGVsUmVmEg4KBnNvdXJjZRgCIAEoCRIXCg9zb3VyY2VfaW5zdGFuY2UYBSABKAkSDAoEaXRlbRgDIAMoDRINCgVzY29yZRgEIAMoAhIrCgVxdWVyeRgGIAEoCzIcLnR1cmJvLnJlc3VsdC52MS5JbnB1dFRva2VucyK1AgoQRXh0cmFjdGlvblJlc3VsdBIoCgVtb2RlbBgBIAEoCzIZLnR1cmJvLnJlc3VsdC52MS5Nb2RlbFJlZhIMCgR2aWV3GAIgASgNEhIKCnNwYW5fc3RhcnQYAyADKA0SEAoIc3Bhbl9lbmQYBCADKA0SDQoFc2NvcmUYBSADKAESEwoLcHJvYmFiaWxpdHkYBiADKAESEgoKbnVsbF9zY29yZRgHIAEoARIYChBudWxsX3Byb2JhYmlsaXR5GAggASgBEhIKCmZyYWdfc3RhcnQYCSADKA0SEAoIZnJhZ19lbmQYCiADKA0SDwoHZnJhZ19hdBgLIAMoDRIMCgR0ZXh0GAwgASgJEiwKB29mZnNldHMYDSABKA4yGy50dXJiby5yZXN1bHQudjEuT2Zmc2V0TW9kZSLlBAoNUmVjb3Jkc1Jlc3VsdBIoCgVtb2RlbBgBIAEoCzIZLnR1cmJvLnJlc3VsdC52MS5Nb2RlbFJlZhIMCgR0ZXh0GAIgASgJEgwKBHZpZXcYAyABKA0SLAoHb2Zmc2V0cxgEIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEhIKCnR5cGVzX25hbWUYBSABKAkSDQoFdHlwZXMYBiADKAkSEgoKcGF0aHNfbmFtZRgHIAEoCRINCgVwYXRocxgIIAMoCRIUCgxjaG9pY2VzX25hbWUYCSABKAkSDwoHY2hvaWNlcxgKIAMoCRITCgtyZWNvcmRfdHlwZRgLIAMoDRIXCg9yZWNvcmRfaW5zdGFuY2UYDCADKA0SGAoQdmFsdWVfZnJhZ19zdGFydBgNIAMoDRIWCg52YWx1ZV9mcmFnX2VuZBgOIAMoDRIVCg12YWx1ZV9mcmFnX2F0GA8gAygNEhQKDHZhbHVlX3JlY29yZBgQIAMoDRISCgp2YWx1ZV9wYXRoGBEgAygNEhMKC3ZhbHVlX3Njb3JlGBIgAygBEhMKC3ZhbHVlX2xvZ2l0GBMgAygBEhMKC3N1cHBvcnRfZW5kGBQgAygNEhYKDnN1cHBvcnRfc291cmNlGBUgAygNEhMKC3N1cHBvcnRfcm93GBYgAygNEhUKDWNob2ljZV9yZWNvcmQYFyADKA0SEwoLY2hvaWNlX3BhdGgYGCADKA0SDgoGY2hvaWNlGBkgAygNEhQKDGNob2ljZV9zY29yZRgaIAMoARIUCgxjaG9pY2VfbG9naXQYGyADKAEijAEKFEFuYWx5emVTdHJlYW1SZXF1ZXN0EjYKBmhlYWRlchgBIAEoCzIkLnR1cmJvLnJlc3VsdC52MS5BbmFseXplU3RyZWFtSGVhZGVySAASNAoIZG9jdW1lbnQYAiABKAsyIC50dXJiby5yZXN1bHQudjEuQW5hbHl6ZURvY3VtZW50SABCBgoEa2luZCJyChNBbmFseXplU3RyZWFtSGVhZGVyEiwKBW9yZGVyGAEgASgOMh0udHVyYm8ucmVzdWx0LnYxLkFuYWx5emVPcmRlchIUCgxtYXhfaW5mbGlnaHQYAiABKA0SFwoPYmF0Y2hfbGluZ2VyX21zGAMgASgNIvgCCg5BbmFseXplT3B0aW9ucxIQCgh0cnVuY2F0ZRgBIAEoDRISCgptYXhfdG9rZW5zGAIgASgNEhMKC3Byb21wdF9yb2xlGAMgASgNEhEKCW5vcm1hbGl6ZRgEIAEoDRIPCgdwb29saW5nGAUgASgNEhIKCm91dHB1dF9kaW0YBiABKA0SFAoMc3BhcnNlX3RvcF9rGAcgASgNEhQKDHNwYXJzZV9mbG9vchgIIAEoAhIUCgx0b2tlbl9zdHJpZGUYCSABKA0SFAoMcXVhbnRpemF0aW9uGAogASgNEhMKC2ludDhfcmFuZ2VzGAsgAygCEhcKD21hdHJ5b3Noa2FfZGltcxgPIAMoDRIdChVlbWl0X3NlbnRlbmNlX3ZlY3RvcnMYECABKAgSFwoPZW1pdF9yb3dfc2hhMjU2GBEgASgIEhcKD3R1cmJvcXVhbnRfYml0cxgSIAEoDRIcChR0dXJib3F1YW50X2NhbGlicmF0ZRgTIAEoCCLXAgoPQW5hbHl6ZURvY3VtZW50EgoKAmlkGAEgASgJEg0KBW1vZGVsGAIgASgJEgwKBHRleHQYAyABKAwSMAoHb3B0aW9ucxgEIAEoCzIfLnR1cmJvLnJlc3VsdC52MS5BbmFseXplT3B0aW9ucxIuCgZvdXRwdXQYBSABKA4yHi50dXJiby5yZXN1bHQudjEuQW5hbHl6ZU91dHB1dBIsCgdvZmZzZXRzGAYgASgOMhsudHVyYm8ucmVzdWx0LnYxLk9mZnNldE1vZGUSMwoHYmluZGluZxgHIAEoCzIdLnR1cmJvLnJlc3VsdC52MS5JbnB1dEJpbmRpbmdIAIgBARI7Cgp2b2NhYnVsYXJ5GAggASgLMiIudHVyYm8ucmVzdWx0LnYxLlZvY2FidWxhcnlCaW5kaW5nSAGIAQFCCgoIX2JpbmRpbmdCDQoLX3ZvY2FidWxhcnkikwQKFUFuYWx5emVTdHJlYW1SZXNwb25zZRIKCgJpZBgBIAEoCRIyCgd2ZWN0b3JzGAIgASgLMh8udHVyYm8ucmVzdWx0LnYxLkFuYWx5emVWZWN0b3JzSAASMgoHZmFpbHVyZRgDIAEoCzIfLnR1cmJvLnJlc3VsdC52MS5BbmFseXplRmFpbHVyZUgAEjoKDHNwYXJzZV90ZXJtcxgEIAEoCzIiLnR1cmJvLnJlc3VsdC52MS5TcGFyc2VUZXJtc1Jlc3VsdEgAEjwKDXRva2VuX3ZlY3RvcnMYBSABKAsyIy50dXJiby5yZXN1bHQudjEuVG9rZW5WZWN0b3JzUmVzdWx0SAASOgoMdmVjdG9yX2NvZGVzGAYgASgLMiIudHVyYm8ucmVzdWx0LnYxLlZlY3RvckNvZGVzUmVzdWx0SAASQAoOZG9jdW1lbnRfZ3JhcGgYCCABKAsyJi50dXJiby5yZXN1bHQudjEuRG9jdW1lbnRHcmFwaFJlc3BvbnNlSAASQgoQbXVsdGlyZXNfdmVjdG9ycxgJIAEoCzImLnR1cmJvLnJlc3VsdC52MS5NdWx0aVJlc1ZlY3RvcnNSZXN1bHRIABIzCgdiaW5kaW5nGAcgASgLMh0udHVyYm8ucmVzdWx0LnYxLklucHV0QmluZGluZ0gBiAEBQgkKB291dGNvbWVCCgoIX2JpbmRpbmcijwEKDkFuYWx5emVWZWN0b3JzEg0KBW1vZGVsGAEgASgJEg8KB3ZlcnNpb24YAiABKAkSCwoDZGltGAMgASgNEgwKBGRhdGEYBCABKAwSFAoMcXVhbnRpemF0aW9uGAUgASgNEiwKBnRva2VucxgGIAEoCzIcLnR1cmJvLnJlc3VsdC52MS5JbnB1dFRva2VucyJKCgtJbnB1dFRva2VucxIMCgRrZXB0GAEgASgNEhEKBHNlZW4YAiABKA1IAIgBARIRCgl0cnVuY2F0ZWQYAyABKAhCBwoFX3NlZW4ikgEKEVZlY3RvckNvZGVzUmVzdWx0Eg0KBW1vZGVsGAEgASgJEg8KB3ZlcnNpb24YAiABKAkSCwoDZGltGAMgASgNEgwKBGRhdGEYBCABKAwSFAoMcXVhbnRpemF0aW9uGAUgASgNEiwKBnRva2VucxgGIAEoCzIcLnR1cmJvLnJlc3VsdC52MS5JbnB1dFRva2VucyKIAgoOVmVjdG9yVGllcldpcmUSCwoDZGltGAEgASgNEgwKBHJvd3MYAiABKA0SDAoEZGF0YRgDIAEoDBINCgVlbXB0eRgEIAMoDRIQCghpbnZfbm9ybRgFIAMoAhIUCgxyYXdfaW52X25vcm0YBiADKAISFgoOY29udGVudF9zaGEyNTYYByABKAwSEgoKcm93X3NoYTI1NhgIIAEoDBIXCg90dXJib3F1YW50X2JpdHMYCSABKA0SHAoUdHVyYm9xdWFudF9jYWxpYnJhdGUYCiABKAgSGgoSdHVyYm9xdWFudF9jb21wYWN0GAsgASgMEhcKD3R1cmJvcXVhbnRfcm93cxgMIAMoDSL1AgoVTXVsdGlSZXNWZWN0b3JzUmVzdWx0EigKBW1vZGVsGAEgASgLMhkudHVyYm8ucmVzdWx0LnYxLk1vZGVsUmVmEhUKDWwyX25vcm1hbGl6ZWQYAiABKAgSLQoEZnVsbBgDIAEoCzIfLnR1cmJvLnJlc3VsdC52MS5WZWN0b3JUaWVyV2lyZRIxCghwcmVmaXhlcxgEIAMoCzIfLnR1cmJvLnJlc3VsdC52MS5WZWN0b3JUaWVyV2lyZRI3CglzZW50ZW5jZXMYBSABKAsyHy50dXJiby5yZXN1bHQudjEuVmVjdG9yVGllcldpcmVIAIgBARIbChNzZW50ZW5jZV9zcGFuX3N0YXJ0GAYgAygNEhkKEXNlbnRlbmNlX3NwYW5fZW5kGAcgAygNEgwKBHRleHQYCCABKAkSLAoHb2Zmc2V0cxgJIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlQgwKCl9zZW50ZW5jZXMiRAoOQW5hbHl6ZUZhaWx1cmUSEgoKdHVyYm9fY29kZRgBIAEoBRINCgVmaWVsZBgCIAEoDRIPCgdtZXNzYWdlGAMgASgJIv8BCgxTdHJlYW1MaW1pdHMSIwobbWF4X3F1ZXVlZF9pdGVtc19wZXJfc3RyZWFtGAEgASgEEiMKG21heF9xdWV1ZWRfYnl0ZXNfcGVyX3N0cmVhbRgCIAEoBBIfChdtYXhfcXVldWVkX2l0ZW1zX3NlcnZlchgDIAEoBBIfChdtYXhfcXVldWVkX2J5dGVzX3NlcnZlchgEIAEoBBIlCh1tYXhfaW5mbGlnaHRfaXRlbXNfcGVyX3N0cmVhbRgFIAEoBBIfChdkZWZhdWx0X2JhdGNoX2xpbmdlcl9tcxgGIAEoBBIbChNtYXhfYmF0Y2hfbGluZ2VyX21zGAcgASgEIqACCglMYXllckluZm8SDQoFbGF5ZXIYASABKAkSEAoIaW5zdGFuY2UYAiABKAkSMAoGc3RhdHVzGAMgASgOMiAudHVyYm8ucmVzdWx0LnYxLkxheWVyV2lyZVN0YXR1cxIRCglhbm5vdGF0b3IYBSABKAkSDwoHdmVyc2lvbhgGIAEoCRIoCgVtb2RlbBgHIAEoCzIZLnR1cmJvLnJlc3VsdC52MS5Nb2RlbFJlZhITCgtjb25maWdfaGFzaBgIIAEoBBINCgVpdGVtcxgJIAEoDRIvCgVlcnJvchgKIAEoCzIbLnR1cmJvLnJlc3VsdC52MS5MYXllckVycm9ySACIAQFCCAoGX2Vycm9ySgQIBBAFUg1zdGF0dXNfZGV0YWlsIlwKFERvY3VtZW50R3JhcGhSZXF1ZXN0Eg0KBWdyYXBoGAEgASgMEjUKCnBpaV9vdXRwdXQYAiABKAsyIS50dXJiby5yZXN1bHQudjEuUGlpT3V0cHV0T3B0aW9ucyL+AQoVRG9jdW1lbnRHcmFwaFJlc3BvbnNlEg0KBWdyYXBoGAEgASgMEioKBmxheWVycxgCIAMoCzIaLnR1cmJvLnJlc3VsdC52MS5MYXllckluZm8SKAoFdmlld3MYAyADKAsyGS50dXJiby5yZXN1bHQudjEuVmlld0luZm8SEwoLc291cmNlX3RleHQYBCABKAkSNgoIZmluZGluZ3MYBSABKAsyJC50dXJiby5yZXN1bHQudjEuVHlwZWREb2N1bWVudFJlc3VsdBIzCgV0eXBlZBgGIAEoCzIkLnR1cmJvLnJlc3VsdC52MS5UeXBlZERvY3VtZW50UmVzdWx0IrEGChFDaHVua0xldmVsc1Jlc3VsdBIMCgR0ZXh0GAEgASgJEgwKBHZpZXcYAiABKA0SLAoHb2Zmc2V0cxgDIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEhgKEGNodW5rX2ZyYWdfc3RhcnQYBCADKA0SFgoOY2h1bmtfZnJhZ19lbmQYBSADKA0SFQoNY2h1bmtfZnJhZ19hdBgGIAMoDRITCgtjaHVua19sZXZlbBgHIAMoDRIUCgxjaHVua19wYXJlbnQYCCADKAUSHAoUY2h1bmtfc2VudGVuY2Vfc3RhcnQYCSADKA0SGgoSY2h1bmtfc2VudGVuY2VfZW5kGAogAygNEhEKCWNodW5rX2N1dBgLIAMoDRIXCg9jaHVua19jdXRfYmxvY2sYDCADKA0SEgoKY2h1bmtfY29zdBgNIAMoAxIaChJjaHVua19tb2RlbF90b2tlbnMYGCADKA0SGQoRY2h1bmtfb3Zlcl9idWRnZXQYGSADKAgSGAoQbGV2ZWxfZnJhZ19zdGFydBgOIAMoDRIWCg5sZXZlbF9mcmFnX2VuZBgPIAMoDRIVCg1sZXZlbF9mcmFnX2F0GBAgAygNEhIKCmxldmVsX2tpbmQYESADKA0SEAoIbGV2ZWxfaXgYEiADKA0SFAoMbGV2ZWxfcGFyZW50GBMgAygFEigKBW1vZGVsGBQgASgLMhkudHVyYm8ucmVzdWx0LnYxLk1vZGVsUmVmEgsKA2RpbRgVIAEoDRIMCgRkYXRhGBYgASgMEg0KBWVtcHR5GBcgAygNEhgKEGNodW5rX3BhZ2Vfc3RhcnQYGiADKA0SFgoOY2h1bmtfcGFnZV9lbmQYGyADKA0SGwoTY2h1bmtfaGFzX3BhZ2Vfc3BhbhgcIAMoCBIVCg1jaHVua19ib3hfcm93GB0gAygNEhYKDmNodW5rX2JveF9wYWdlGB4gAygNEhQKDGNodW5rX2JveF94MBgfIAMoAhIUCgxjaHVua19ib3hfeTAYICADKAISFAoMY2h1bmtfYm94X3gxGCEgAygCEhQKDGNodW5rX2JveF95MRgiIAMoAiKMBwoWQW5hbHl6ZVBpcGVsaW5lUmVxdWVzdBIOCgZkb2NfaWQYASABKAkSDAoEdGV4dBgCIAEoCRIUCgxzb3VyY2VfYnl0ZXMYAyABKAwSLAoHb2Zmc2V0cxgEIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEg8KB3Byb2ZpbGUYBSABKAkSDQoFc3RlcHMYBiADKAkSDQoFbW9kZWwYByABKAkSFQoNaW5pdGlhbF9ncmFwaBgIIAEoDBI2Cg5zdHJ1Y3R1cmVfc2VlZBgJIAEoCzIeLnR1cmJvLnJlc3VsdC52MS5TdHJ1Y3R1cmVTZWVkEhUKDW9wZXJhdGlvbl9rZXkYCiABKAkSNQoKcGlpX291dHB1dBgLIAEoCzIhLnR1cmJvLnJlc3VsdC52MS5QaWlPdXRwdXRPcHRpb25zEj0KDXBpaV9yZWRhY3Rpb24YDCABKAsyJi50dXJiby5yZXN1bHQudjEuUGlpUmVkYWN0aW9uU2VsZWN0aW9uEjMKB2JpbmRpbmcYDSABKAsyHS50dXJiby5yZXN1bHQudjEuSW5wdXRCaW5kaW5nSACIAQESMgoJb3Blbl9zcGFuGA4gASgLMh8udHVyYm8ucmVzdWx0LnYxLk9wZW5TcGFuU2NoZW1hEjYKCXJlbGF0aW9ucxgPIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5PcGVuUmVsYXRpb25TY2hlbWESFgoOcmVsYXRpb25fbW9kZWwYECABKAkSOwoKdm9jYWJ1bGFyeRgRIAEoCzIiLnR1cmJvLnJlc3VsdC52MS5Wb2NhYnVsYXJ5QmluZGluZ0gBiAEBEj4KDHR5cGVkX3Jlc3VsdBgSIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5UeXBlZFJlc3VsdE9wdGlvbnNIAogBARI3CgxjaHVua19idWRnZXQYEyABKAsyHC50dXJiby5yZXN1bHQudjEuQ2h1bmtCdWRnZXRIA4gBARIyCgVxdWVyeRgUIAEoCzIeLnR1cmJvLnJlc3VsdC52MS5QaXBlbGluZVF1ZXJ5SASIAQESGwoTcGlwZXN0cmVhbV9kb2N1bWVudBgVIAEoDEIKCghfYmluZGluZ0INCgtfdm9jYWJ1bGFyeUIPCg1fdHlwZWRfcmVzdWx0Qg8KDV9jaHVua19idWRnZXRCCAoGX3F1ZXJ5Ik0KC0NodW5rQnVkZ2V0EhIKCm1heF90b2tlbnMYASABKA0SFQoNdGFyZ2V0X3Rva2VucxgCIAEoDRITCgtzaXplX3dlaWdodBgDIAEoDSJFCg1QaXBlbGluZVF1ZXJ5EgwKBHRleHQYASABKAkSFAoMcmVyYW5rX21vZGVsGAIgASgJEhAKCHFhX21vZGVsGAMgASgJImQKElR5cGVkUmVzdWx0T3B0aW9ucxIMCgR2aWV3GAEgASgNEiwKB29mZnNldHMYAiABKA4yGy50dXJiby5yZXN1bHQudjEuT2Zmc2V0TW9kZRISCgpjaHVua190ZXh0GAMgASgIIuYBCg5PcGVuU3BhblNjaGVtYRIOCgZsYWJlbHMYASADKAkSFgoJdGhyZXNob2xkGAIgASgCSACIAQESDgoGbmVzdGVkGAMgASgIEg8KB3Byb21wdHMYBCADKAkSMQoIZW5zZW1ibGUYBSABKAsyHy50dXJiby5yZXN1bHQudjEuRW50aXR5RW5zZW1ibGUSFQoNdG9rZW5fd2luZG93cxgGIAEoCBIzCgtsYWJlbF9zcGVjcxgHIAMoCzIeLnR1cmJvLnJlc3VsdC52MS5PcGVuU3BhbkxhYmVsQgwKCl90aHJlc2hvbGQidwoNT3BlblNwYW5MYWJlbBIMCgRuYW1lGAEgASgJEhMKBnByb21wdBgCIAEoCUgAiAEBEhAKA2lyaRgDIAEoCUgBiAEBEhMKBnNjaGVtZRgEIAEoCUgCiAEBQgkKB19wcm9tcHRCBgoEX2lyaUIJCgdfc2NoZW1lIj4KDkVudGl0eUVuc2VtYmxlEhkKEWFkZGl0aW9uYWxfbW9kZWxzGAEgAygJEhEKCW1pbl92b3RlcxgCIAEoDSKHAQoST3BlblJlbGF0aW9uU2NoZW1hEjIKBmxhYmVscxgBIAMoCzIiLnR1cmJvLnJlc3VsdC52MS5PcGVuUmVsYXRpb25MYWJlbBIWCgl0aHJlc2hvbGQYAiABKAJIAIgBARIXCg93aXRoaW5fc2VudGVuY2UYAyABKAhCDAoKX3RocmVzaG9sZCKzAQoRT3BlblJlbGF0aW9uTGFiZWwSDAoEbmFtZRgBIAEoCRIWCgl0aHJlc2hvbGQYAiABKAJIAIgBARIRCglzeW1tZXRyaWMYAyABKAgSDgoGZG9tYWluGAQgAygJEg0KBXJhbmdlGAUgAygJEhAKA2lyaRgGIAEoCUgBiAEBEhMKBnNjaGVtZRgHIAEoCUgCiAEBQgwKCl90aHJlc2hvbGRCBgoEX2lyaUIJCgdfc2NoZW1lIk4KDVN0cnVjdHVyZVNlZWQSDAoEdGV4dBgBIAEoCRIvCgZibG9ja3MYAiADKAsyHy50dXJiby5yZXN1bHQudjEuU3RydWN0dXJlQmxvY2sijgEKDlN0cnVjdHVyZUJsb2NrEjEKBGtpbmQYASABKA4yIy50dXJiby5yZXN1bHQudjEuU3RydWN0dXJlQmxvY2tLaW5kEg0KBXN0YXJ0GAIgASgNEgsKA2VuZBgDIAEoDRINCgVsZXZlbBgEIAEoDRITCgZwYXJlbnQYBSABKA1IAIgBAUIJCgdfcGFyZW50ItYCChdBbmFseXplUHJvZ3Jlc3NpdmVFdmVudBIQCghzZXF1ZW5jZRgBIAEoBBIzCgdzdGFydGVkGAIgASgLMiAudHVyYm8ucmVzdWx0LnYxLkFuYWx5c2lzU3RhcnRlZEgAEjsKDGxheWVyc19yZWFkeRgDIAEoCzIjLnR1cmJvLnJlc3VsdC52MS5BbmFseXNpc0xheWVyQmF0Y2hIABI7CgtzdGVwX2ZhaWxlZBgEIAEoCzIkLnR1cmJvLnJlc3VsdC52MS5BbmFseXNpc1N0ZXBGYWlsdXJlSAASOgoIY29tcGxldGUYBSABKAsyJi50dXJiby5yZXN1bHQudjEuRG9jdW1lbnRHcmFwaFJlc3BvbnNlSAASNQoHcmVjZWlwdBgGIAEoCzIiLnR1cmJvLnJlc3VsdC52MS5Qcm9jZXNzaW5nUmVjZWlwdEgAQgcKBWV2ZW50IosBCg9BbmFseXNpc1N0YXJ0ZWQSDgoGZG9jX2lkGAEgASgJEiwKB29mZnNldHMYAiABKA4yGy50dXJiby5yZXN1bHQudjEuT2Zmc2V0TW9kZRIQCghzdGVwX2lkcxgDIAMoCRIoCgV2aWV3cxgEIAMoCzIZLnR1cmJvLnJlc3VsdC52MS5WaWV3SW5mbyK1AQoSQW5hbHlzaXNMYXllckJhdGNoEhYKDmNvbXBsZXRlZF9zdGVwGAEgASgJEg0KBXN0YWdlGAIgASgNEhMKC2R1cmF0aW9uX3VzGAMgASgEEioKBmxheWVycxgEIAMoCzIaLnR1cmJvLnJlc3VsdC52MS5MYXllckluZm8SKAoFdmlld3MYBSADKAsyGS50dXJiby5yZXN1bHQudjEuVmlld0luZm8SDQoFZ3JhcGgYBiABKAwi8AEKE0FuYWx5c2lzU3RlcEZhaWx1cmUSDwoHc3RlcF9pZBgBIAEoCRINCgVzdGFnZRgCIAEoDRITCgtkdXJhdGlvbl91cxgDIAEoBBIwCgdmYWlsdXJlGAQgASgLMh8udHVyYm8ucmVzdWx0LnYxLkFuYWx5emVGYWlsdXJlEhoKEnNraXBwZWRfZGVwZW5kZW50cxgFIAMoCRIqCgZsYXllcnMYBiADKAsyGi50dXJiby5yZXN1bHQudjEuTGF5ZXJJbmZvEioKBWVycm9yGAcgASgLMhsudHVyYm8ucmVzdWx0LnYxLkxheWVyRXJyb3IiNgoTTGF5ZXJJbnN0YW5jZUZpbHRlchINCgVsYXllchgBIAEoCRIQCghpbnN0YW5jZRgCIAEoCSLkAgoVRG9jdW1lbnRXaW5kb3dSZXF1ZXN0Eg0KBWdyYXBoGAEgASgMEgwKBHZpZXcYAiABKA0SLAoHb2Zmc2V0cxgDIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEhEKCXBhZ2Vfc2l6ZRgEIAEoDRIMCgRwYWdlGAUgASgNEhUKDWZpbHRlcl9sYXllcnMYBiADKAkSRAoWZmlsdGVyX2xheWVyX2luc3RhbmNlcxgKIAMoCzIkLnR1cmJvLnJlc3VsdC52MS5MYXllckluc3RhbmNlRmlsdGVyEhcKD2hlYXRtYXBfYnVja2V0cxgHIAEoDRIdChB4cmF5X3RhcmdldF92aWV3GAggASgNSACIAQESNQoKcGlpX291dHB1dBgJIAEoCzIhLnR1cmJvLnJlc3VsdC52MS5QaWlPdXRwdXRPcHRpb25zQhMKEV94cmF5X3RhcmdldF92aWV3ItIBChlEb2N1bWVudFNoYXBlU3VtbWFyeVByb3RvEgwKBHZpZXcYASABKA0SEwoLdG90YWxfYnl0ZXMYAiABKA0SEwoLdG90YWxfdW5pdHMYAyABKA0SEgoKdmlld19jb3VudBgEIAEoDRITCgtsYXllcl9jb3VudBgFIAEoDRIqCgZsYXllcnMYBiADKAsyGi50dXJiby5yZXN1bHQudjEuTGF5ZXJJbmZvEigKBXZpZXdzGAcgAygLMhkudHVyYm8ucmVzdWx0LnYxLlZpZXdJbmZvIqYBChNEb2N1bWVudFdpbmRvd1Byb3RvEgwKBHZpZXcYASABKA0SEgoKYnl0ZV9zdGFydBgCIAEoDRIQCghieXRlX2VuZBgDIAEoDRINCgVzdGFydBgEIAEoDRILCgNlbmQYBSABKA0SDAoEcGFnZRgGIAEoDRISCgpwYWdlX2NvdW50GAcgASgNEg8KB2NsYW1wZWQYCCABKAgSDAoEdGV4dBgJIAEoCSJlChZTZWdtZW50QW5ub3RhdGlvblByb3RvEg0KBWxheWVyGAEgASgJEhAKCGluc3RhbmNlGAIgASgJEgwKBGl0ZW0YAyABKA0SDQoFbGFiZWwYBCABKAkSDQoFc2NvcmUYBSABKAEifgoUQ29tYmluZWRTZWdtZW50UHJvdG8SDQoFc3RhcnQYASABKA0SCwoDZW5kGAIgASgNEgwKBHRleHQYAyABKAkSPAoLYW5ub3RhdGlvbnMYBCADKAsyJy50dXJiby5yZXN1bHQudjEuU2VnbWVudEFubm90YXRpb25Qcm90byJSChFEb2N1bWVudENoaXBQcm90bxINCgVsYXllchgBIAEoCRIQCghpbnN0YW5jZRgCIAEoCRINCgVsYWJlbBgDIAEoCRINCgVzY29yZRgEIAEoASKgAQoSSGVhdG1hcEJ1Y2tldFByb3RvEg0KBXN0YXJ0GAEgASgNEgsKA2VuZBgCIAEoDRINCgVzY29yZRgDIAEoAhINCgVjb3VudBgEIAEoDRIZCgxwcmltYXJ5X2l0ZW0YBSABKA1IAIgBARISCgpieXRlX3N0YXJ0GAYgASgNEhAKCGJ5dGVfZW5kGAcgASgNQg8KDV9wcmltYXJ5X2l0ZW0ilgEKEEhlYXRtYXBMYW5lUHJvdG8SCgoCaWQYASABKAkSDAoEa2luZBgCIAEoCRIMCgR2aWV3GAMgASgNEhEKCW1pbl9zY29yZRgEIAEoAhIRCgltYXhfc2NvcmUYBSABKAISNAoHYnVja2V0cxgGIAMoCzIjLnR1cmJvLnJlc3VsdC52MS5IZWF0bWFwQnVja2V0UHJvdG8ivwEKEFhyYXlFZGl0UnVuUHJvdG8SFAoMcGFyZW50X3N0YXJ0GAEgASgNEhIKCnBhcmVudF9lbmQYAiABKA0SEwoLY2hpbGRfc3RhcnQYAyABKA0SEQoJY2hpbGRfZW5kGAQgASgNEjAKBGtpbmQYBSABKA4yIi50dXJiby5yZXN1bHQudjEuWHJheUVkaXRLaW5kUHJvdG8SEwoLcGFyZW50X3RleHQYBiABKAkSEgoKY2hpbGRfdGV4dBgHIAEoCSLYAQoUWHJheVN0ZXBTdW1tYXJ5UHJvdG8SDAoEdmlldxgBIAEoDRIYCgtwYXJlbnRfdmlldxgCIAEoDUgAiAEBEhAKCGluc3RhbmNlGAMgASgJEhEKCWFubm90YXRvchgEIAEoCRIPCgd2ZXJzaW9uGAUgASgJEhMKC2NvbmZpZ19oYXNoGAYgASgEEhIKCmVkaXRfY291bnQYByABKA0SFAoMcGFyZW50X2J5dGVzGAggASgNEhMKC2NoaWxkX2J5dGVzGAkgASgNQg4KDF9wYXJlbnRfdmlldyLRAQoWTm9ybWFsaXphdGlvblhyYXlQcm90bxIRCglmcm9tX3ZpZXcYASABKA0SDwoHdG9fdmlldxgCIAEoDRIsCgdvZmZzZXRzGAMgASgOMhsudHVyYm8ucmVzdWx0LnYxLk9mZnNldE1vZGUSLwoEcnVucxgEIAMoCzIhLnR1cmJvLnJlc3VsdC52MS5YcmF5RWRpdFJ1blByb3RvEjQKBXN0ZXBzGAUgAygLMiUudHVyYm8ucmVzdWx0LnYxLlhyYXlTdGVwU3VtbWFyeVByb3RvIv8CChZEb2N1bWVudFdpbmRvd1Jlc3BvbnNlEjsKB3N1bW1hcnkYASABKAsyKi50dXJiby5yZXN1bHQudjEuRG9jdW1lbnRTaGFwZVN1bW1hcnlQcm90bxI0CgZ3aW5kb3cYAiABKAsyJC50dXJiby5yZXN1bHQudjEuRG9jdW1lbnRXaW5kb3dQcm90bxI3CghzZWdtZW50cxgDIAMoCzIlLnR1cmJvLnJlc3VsdC52MS5Db21iaW5lZFNlZ21lbnRQcm90bxI6Cg5kb2N1bWVudF9jaGlwcxgEIAMoCzIiLnR1cmJvLnJlc3VsdC52MS5Eb2N1bWVudENoaXBQcm90bxI4Cg1oZWF0bWFwX2xhbmVzGAUgAygLMiEudHVyYm8ucmVzdWx0LnYxLkhlYXRtYXBMYW5lUHJvdG8SOgoEeHJheRgGIAEoCzInLnR1cmJvLnJlc3VsdC52MS5Ob3JtYWxpemF0aW9uWHJheVByb3RvSACIAQFCBwoFX3hyYXkiggEKCkJ1ZGdldFNwZWMSDAoEbmFtZRgBIAEoCRISCgptYXhfdG9rZW5zGAIgASgNEhUKDXRhcmdldF90b2tlbnMYAyABKA0SEwoLc2l6ZV93ZWlnaHQYBCABKA0SEAoIb3ZlcmhlYWQYBSABKA0SFAoMZmlsbF9hbmRfY3V0GAYgASgIIpUDChRQcm9qZWN0Q2h1bmtzUmVxdWVzdBINCgVncmFwaBgBIAEoDBIsCgdvZmZzZXRzGAIgASgOMhsudHVyYm8ucmVzdWx0LnYxLk9mZnNldE1vZGUSEAoIcGNhX2RpbXMYAyABKA0SGgoSbWF4X3N0YWNrX3NlZ21lbnRzGAQgASgNEhsKE2luY2x1ZGVfZHJpZnRfY3VydmUYBSABKAgSHwoXaW5jbHVkZV9zdHJhdGVneV9tYXRyaXgYBiABKAgSNQoQc3RyYXRlZ3lfYnVkZ2V0cxgHIAMoCzIbLnR1cmJvLnJlc3VsdC52MS5CdWRnZXRTcGVjEjUKCnBpaV9vdXRwdXQYCCABKAsyIS50dXJiby5yZXN1bHQudjEuUGlpT3V0cHV0T3B0aW9ucxI7CghwYWlyd2lzZRgJIAEoCzIkLnR1cmJvLnJlc3VsdC52MS5QYWlyd2lzZUNvc2luZXNTcGVjSACIAQESEgoFcXVlcnkYCiABKAlIAYgBAUILCglfcGFpcndpc2VCCAoGX3F1ZXJ5IjcKE1BhaXJ3aXNlQ29zaW5lc1NwZWMSDQoFbGV2ZWwYASABKA0SEQoJbWF4X2l0ZW1zGAIgASgNIkUKFFBhaXJ3aXNlQ29zaW5lc1Byb3RvEg0KBWxldmVsGAEgASgNEg0KBWl0ZW1zGAIgAygNEg8KB2Nvc2luZXMYAyADKAIiVwoPUXVlcnlQb2ludFByb3RvEgkKAXgYASABKAISCQoBeRgCIAEoAhIJCgF6GAMgASgCEg8KB2Nvc2luZXMYBCADKAISEgoKbW9kZWxfbmFtZRgFIAEoCSKwAQoTUHJvamVjdGVkUG9pbnRQcm90bxIMCgRpdGVtGAEgASgNEg0KBXN0YXJ0GAIgASgNEgsKA2VuZBgDIAEoDRINCgVsZXZlbBgEIAEoDRIJCgF4GAUgASgCEgkKAXkYBiABKAISCQoBehgHIAEoAhINCgVlbXB0eRgIIAEoCBIcCg9hZGphY2VudF9jb3NpbmUYCSABKAJIAIgBAUISChBfYWRqYWNlbnRfY29zaW5lIqUBChVWZWN0b3JQcm9qZWN0aW9uUHJvdG8SKAoFbW9kZWwYASABKAsyGS50dXJiby5yZXN1bHQudjEuTW9kZWxSZWYSEAoIcGNhX2RpbXMYAiABKA0SGgoSZXhwbGFpbmVkX3ZhcmlhbmNlGAMgAygCEjQKBnBvaW50cxgEIAMoCzIkLnR1cmJvLnJlc3VsdC52MS5Qcm9qZWN0ZWRQb2ludFByb3RvIvsBChJEcmlmdEdhcFBvaW50UHJvdG8SEAoIc2VudGVuY2UYASABKA0SEgoKZ2FwX29mZnNldBgCIAEoDRIdChByYXdfY29zaW5lX21pY3JvGAMgASgDSACIAQESIgoVc21vb3RoZWRfY29zaW5lX21pY3JvGAQgASgDSAGIAQESGQoRZGVwdGhfc2NvcmVfbWljcm8YBSABKAMSDAoEY29zdBgGIAEoBRIOCgZyZWFzb24YByABKA0SFAoMaXNfY2h1bmtfY3V0GAggASgIQhMKEV9yYXdfY29zaW5lX21pY3JvQhgKFl9zbW9vdGhlZF9jb3NpbmVfbWljcm8ibwoXQm91bmRhcnlEcmlmdEN1cnZlUHJvdG8SDgoGd2luZG93GAEgASgNEhEKCXNtb290aGluZxgCIAEoDRIxCgRnYXBzGAMgAygLMiMudHVyYm8ucmVzdWx0LnYxLkRyaWZ0R2FwUG9pbnRQcm90byKiAQoWVGVybVdlaWdodFNlZ21lbnRQcm90bxIMCgR0ZXJtGAEgASgJEg8KB3Rlcm1faWQYAiABKA0SEQoJZnJlcXVlbmN5GAMgASgNEg4KBndlaWdodBgEIAEoAhINCgVzaGFyZRgFIAEoAhITCgtpc19leHBhbmRlZBgGIAEoCBIRCglvY2Nfc3RhcnQYByADKA0SDwoHb2NjX2VuZBgIIAMoDSLsAQoUVGVybVZlY3RvclN0YWNrUHJvdG8SDAoEdW5pdBgBIAEoDRI5CghzZWdtZW50cxgCIAMoCzInLnR1cmJvLnJlc3VsdC52MS5UZXJtV2VpZ2h0U2VnbWVudFByb3RvEhMKC3RvdGFsX3Rlcm1zGAMgASgNEhcKD3RvdGFsX2ZyZXF1ZW5jeRgEIAEoBBIUCgx0b3RhbF93ZWlnaHQYBSABKAISGAoQb3RoZXJfdGVybV9jb3VudBgGIAEoDRIXCg9vdGhlcl9mcmVxdWVuY3kYByABKAQSFAoMb3RoZXJfd2VpZ2h0GAggASgCIogBChBDdXREZWNpc2lvblByb3RvEg0KBWNodW5rGAEgASgNEhEKCWJlc3RfY29zdBgCIAEoAxIdChBzZWNvbmRfYmVzdF9jb3N0GAMgASgDSACIAQESEwoGbWFyZ2luGAQgASgDSAGIAQFCEwoRX3NlY29uZF9iZXN0X2Nvc3RCCQoHX21hcmdpbiJ+Cg5DaHVua1BsYW5Qcm90bxISCgpjdXRfc3RhcnRzGAEgAygNEhQKDGNodW5rX3Rva2VucxgCIAMoDRITCgtjaHVua19jb3N0cxgDIAMoAxISCgp0b3RhbF9jb3N0GAQgASgDEhkKEW92ZXJfYnVkZ2V0X2NvdW50GAUgASgNIv0CChxTdHJhdGVneUNvbXBhcmlzb25FbnRyeVByb3RvEgwKBG5hbWUYASABKAkSKwoGYnVkZ2V0GAIgASgLMhsudHVyYm8ucmVzdWx0LnYxLkJ1ZGdldFNwZWMSEwoLY2h1bmtfY291bnQYAyABKA0SGQoRb3Zlcl9idWRnZXRfY291bnQYBCABKA0SEgoKdG90YWxfY29zdBgFIAEoAxIiChptYXRjaGVkX2N1dHNfd2l0aF9iYXNlbGluZRgGIAEoDRIjChtkaXNhZ3JlZW1lbnRzX3dpdGhfYmFzZWxpbmUYByABKA0SEgoKY3V0X3N0YXJ0cxgIIAMoDRI6CgxmaWxsX2FuZF9jdXQYCSABKAsyHy50dXJiby5yZXN1bHQudjEuQ2h1bmtQbGFuUHJvdG9IAIgBARI0CglkZWNpc2lvbnMYCiADKAsyIS50dXJiby5yZXN1bHQudjEuQ3V0RGVjaXNpb25Qcm90b0IPCg1fZmlsbF9hbmRfY3V0IlgKE1N0cmF0ZWd5TWF0cml4UHJvdG8SQQoKc3RyYXRlZ2llcxgBIAMoCzItLnR1cmJvLnJlc3VsdC52MS5TdHJhdGVneUNvbXBhcmlzb25FbnRyeVByb3RvIq0EChVQcm9qZWN0Q2h1bmtzUmVzcG9uc2USOgoKcHJvamVjdGlvbhgBIAEoCzImLnR1cmJvLnJlc3VsdC52MS5WZWN0b3JQcm9qZWN0aW9uUHJvdG8SQgoLZHJpZnRfY3VydmUYAiABKAsyKC50dXJiby5yZXN1bHQudjEuQm91bmRhcnlEcmlmdEN1cnZlUHJvdG9IAIgBARJAChFjaHVua190ZXJtX3N0YWNrcxgDIAMoCzIlLnR1cmJvLnJlc3VsdC52MS5UZXJtVmVjdG9yU3RhY2tQcm90bxJHChNkb2N1bWVudF90ZXJtX3N0YWNrGAQgASgLMiUudHVyYm8ucmVzdWx0LnYxLlRlcm1WZWN0b3JTdGFja1Byb3RvSAGIAQESQgoPc3RyYXRlZ3lfbWF0cml4GAUgASgLMiQudHVyYm8ucmVzdWx0LnYxLlN0cmF0ZWd5TWF0cml4UHJvdG9IAogBARI8CghwYWlyd2lzZRgGIAEoCzIlLnR1cmJvLnJlc3VsdC52MS5QYWlyd2lzZUNvc2luZXNQcm90b0gDiAEBEjQKBXF1ZXJ5GAcgASgLMiAudHVyYm8ucmVzdWx0LnYxLlF1ZXJ5UG9pbnRQcm90b0gEiAEBQg4KDF9kcmlmdF9jdXJ2ZUIWChRfZG9jdW1lbnRfdGVybV9zdGFja0ISChBfc3RyYXRlZ3lfbWF0cml4QgsKCV9wYWlyd2lzZUIICgZfcXVlcnkiGgoYTGlzdE91dHB1dEZvcm1hdHNSZXF1ZXN0IsIBChtPdXRwdXRGb3JtYXREZXNjcmlwdG9yUHJvdG8SEQoJZm9ybWF0X2lkGAEgASgJEhQKDGRpc3BsYXlfbmFtZRgCIAEoCRISCgptZWRpYV90eXBlGAMgASgJEhYKDmZpbGVfZXh0ZW5zaW9uGAQgASgJEg4KBmJpbmFyeRgFIAEoCBIQCghsb3NzbGVzcxgGIAEoCBIXCg9yZXF1aXJlZF9sYXllcnMYByADKAkSEwoLZGVzY3JpcHRpb24YCCABKAkiWgoZTGlzdE91dHB1dEZvcm1hdHNSZXNwb25zZRI9Cgdmb3JtYXRzGAEgAygLMiwudHVyYm8ucmVzdWx0LnYxLk91dHB1dEZvcm1hdERlc2NyaXB0b3JQcm90byKuAQoVRm9ybWF0RG9jdW1lbnRSZXF1ZXN0Eg4KBmRvY19pZBgBIAEoCRINCgVncmFwaBgCIAEoDBIRCglmb3JtYXRfaWQYAyABKAkSLAoHb2Zmc2V0cxgEIAEoDjIbLnR1cmJvLnJlc3VsdC52MS5PZmZzZXRNb2RlEjUKCnBpaV9vdXRwdXQYBSABKAsyIS50dXJiby5yZXN1bHQudjEuUGlpT3V0cHV0T3B0aW9ucyJoChZGb3JtYXREb2N1bWVudFJlc3BvbnNlEhEKCWZvcm1hdF9pZBgBIAEoCRISCgptZWRpYV90eXBlGAIgASgJEhYKDmZpbGVfZXh0ZW5zaW9uGAMgASgJEg8KB2NvbnRlbnQYBCABKAwiMQoLTW9kZWxTb3VyY2USEgoKcmVwb3NpdG9yeRgBIAEoCRIOCgZjb21taXQYAiABKAkqcAoPUnVudGltZUxvZ0xldmVsEiEKHVJVTlRJTUVfTE9HX0xFVkVMX1VOU1BFQ0lGSUVEEAASGwoXUlVOVElNRV9MT0dfTEVWRUxfRVJST1IQARIdChlSVU5USU1FX0xPR19MRVZFTF9XQVJOSU5HEAIqygEKDURldmljZUJhY2tlbmQSHgoaREVWSUNFX0JBQ0tFTkRfVU5TUEVDSUZJRUQQABIWChJERVZJQ0VfQkFDS0VORF9DUFUQARIXChNERVZJQ0VfQkFDS0VORF9DVURBEAISHAoYREVWSUNFX0JBQ0tFTkRfTEVWRUxaRVJPEAMSGAoUREVWSUNFX0JBQ0tFTkRfTUVUQUwQBBIYChRERVZJQ0VfQkFDS0VORF9IQUlMTxAFEhYKEkRFVklDRV9CQUNLRU5EX05QVRAGKn4KCkRldmljZUtpbmQSGwoXREVWSUNFX0tJTkRfVU5TUEVDSUZJRUQQABITCg9ERVZJQ0VfS0lORF9DUFUQARITCg9ERVZJQ0VfS0lORF9HUFUQAhIUChBERVZJQ0VfS0lORF9JR1BVEAMSEwoPREVWSUNFX0tJTkRfTlBVEAQqlQEKBUR0eXBlEhUKEURUWVBFX1VOU1BFQ0lGSUVEEAASDAoIRFRZUEVfSTgQARIMCghEVFlQRV9VOBACEg0KCURUWVBFX0kzMhADEg0KCURUWVBFX0k2NBAEEg0KCURUWVBFX0YxNhAFEg4KCkRUWVBFX0JGMTYQBhINCglEVFlQRV9GMzIQBxINCglEVFlQRV9GNjQQCCpnCglQcmVjaXNpb24SGQoVUFJFQ0lTSU9OX1VOU1BFQ0lGSUVEEAASEwoPUFJFQ0lTSU9OX01PREVMEAESFQoRUFJFQ0lTSU9OX0ZBU1RFU1QQAhITCg9QUkVDSVNJT05fRVhBQ1QQAypFCgxBbmFseXplT3JkZXISFwoTQU5BTFlaRV9PUkRFUl9JTlBVVBAAEhwKGEFOQUxZWkVfT1JERVJfQ09NUExFVElPThABKtcBCg1BbmFseXplT3V0cHV0EhoKFkFOQUxZWkVfT1VUUFVUX1ZFQ1RPUlMQABIfChtBTkFMWVpFX09VVFBVVF9TUEFSU0VfVEVSTVMQARIgChxBTkFMWVpFX09VVFBVVF9UT0tFTl9WRUNUT1JTEAISHwobQU5BTFlaRV9PVVRQVVRfVkVDVE9SX0NPREVTEAMSIQodQU5BTFlaRV9PVVRQVVRfRE9DVU1FTlRfR1JBUEgQBBIjCh9BTkFMWVpFX09VVFBVVF9NVUxUSVJFU19WRUNUT1JTEAUq4gQKElN0cnVjdHVyZUJsb2NrS2luZBIkCiBTVFJVQ1RVUkVfQkxPQ0tfS0lORF9VTlNQRUNJRklFRBAAEiAKHFNUUlVDVFVSRV9CTE9DS19LSU5EX1NFQ1RJT04QARIgChxTVFJVQ1RVUkVfQkxPQ0tfS0lORF9IRUFESU5HEAISIgoeU1RSVUNUVVJFX0JMT0NLX0tJTkRfUEFSQUdSQVBIEAMSHQoZU1RSVUNUVVJFX0JMT0NLX0tJTkRfTElTVBAEEiIKHlNUUlVDVFVSRV9CTE9DS19LSU5EX0xJU1RfSVRFTRAFEh4KGlNUUlVDVFVSRV9CTE9DS19LSU5EX1RBQkxFEAYSIgoeU1RSVUNUVVJFX0JMT0NLX0tJTkRfVEFCTEVfUk9XEAcSIwofU1RSVUNUVVJFX0JMT0NLX0tJTkRfVEFCTEVfQ0VMTBAIEh0KGVNUUlVDVFVSRV9CTE9DS19LSU5EX0NPREUQCRIeChpTVFJVQ1RVUkVfQkxPQ0tfS0lORF9RVU9URRAKEiAKHFNUUlVDVFVSRV9CTE9DS19LSU5EX0NBUFRJT04QCxIhCh1TVFJVQ1RVUkVfQkxPQ0tfS0lORF9GT09UTk9URRAMEiQKIFNUUlVDVFVSRV9CTE9DS19LSU5EX1BBR0VfSEVBREVSEA0SJAogU1RSVUNUVVJFX0JMT0NLX0tJTkRfUEFHRV9GT09URVIQDhIjCh9TVFJVQ1RVUkVfQkxPQ0tfS0lORF9MT09TRV9MSVNUEA8SHQoZU1RSVUNUVVJFX0JMT0NLX0tJTkRfSFRNTBAQKpsBChFYcmF5RWRpdEtpbmRQcm90bxIeChpYUkFZX0VESVRfS0lORF9QUk9UT19FUVVBTBAAEiEKHVhSQVlfRURJVF9LSU5EX1BST1RPX1JFUExBQ0VEEAESIQodWFJBWV9FRElUX0tJTkRfUFJPVE9fSU5TRVJURUQQAhIgChxYUkFZX0VESVRfS0lORF9QUk9UT19ERUxFVEVEEAMykxUKD0FuYWx5c2lzU2VydmljZRJdCgxDYXBhYmlsaXRpZXMSJC50dXJiby5yZXN1bHQudjEuQ2FwYWJpbGl0aWVzUmVxdWVzdBolLnR1cmJvLnJlc3VsdC52MS5DYXBhYmlsaXRpZXNSZXNwb25zZSIAElcKCkxvYWRCdW5kbGUSIi50dXJiby5yZXN1bHQudjEuTG9hZEJ1bmRsZVJlcXVlc3QaIy50dXJiby5yZXN1bHQudjEuTG9hZEJ1bmRsZVJlc3BvbnNlIgASXQoMVW5sb2FkQnVuZGxlEiQudHVyYm8ucmVzdWx0LnYxLlVubG9hZEJ1bmRsZVJlcXVlc3QaJS50dXJiby5yZXN1bHQudjEuVW5sb2FkQnVuZGxlUmVzcG9uc2UiABJdCgxSZWxvYWRDb25maWcSJC50dXJiby5yZXN1bHQudjEuUmVsb2FkQ29uZmlnUmVxdWVzdBolLnR1cmJvLnJlc3VsdC52MS5SZWxvYWRDb25maWdSZXNwb25zZSIAEmAKFFJvdW5kVHJpcFNwYXJzZVRlcm1zEiIudHVyYm8ucmVzdWx0LnYxLlNwYXJzZVRlcm1zUmVzdWx0GiIudHVyYm8ucmVzdWx0LnYxLlNwYXJzZVRlcm1zUmVzdWx0IgASYwoVUm91bmRUcmlwVG9rZW5WZWN0b3JzEiMudHVyYm8ucmVzdWx0LnYxLlRva2VuVmVjdG9yc1Jlc3VsdBojLnR1cmJvLnJlc3VsdC52MS5Ub2tlblZlY3RvcnNSZXN1bHQiABJsChhSb3VuZFRyaXBNdWx0aVJlc1ZlY3RvcnMSJi50dXJiby5yZXN1bHQudjEuTXVsdGlSZXNWZWN0b3JzUmVzdWx0GiYudHVyYm8ucmVzdWx0LnYxLk11bHRpUmVzVmVjdG9yc1Jlc3VsdCIAEmMKFVJvdW5kVHJpcFJlcmFua1Njb3JlcxIjLnR1cmJvLnJlc3VsdC52MS5SZXJhbmtTY29yZXNSZXN1bHQaIy50dXJiby5yZXN1bHQudjEuUmVyYW5rU2NvcmVzUmVzdWx0IgASXQoTUm91bmRUcmlwRXh0cmFjdGlvbhIhLnR1cmJvLnJlc3VsdC52MS5FeHRyYWN0aW9uUmVzdWx0GiEudHVyYm8ucmVzdWx0LnYxLkV4dHJhY3Rpb25SZXN1bHQiABJUChBSb3VuZFRyaXBSZWNvcmRzEh4udHVyYm8ucmVzdWx0LnYxLlJlY29yZHNSZXN1bHQaHi50dXJiby5yZXN1bHQudjEuUmVjb3Jkc1Jlc3VsdCIAEmAKFFJvdW5kVHJpcENodW5rTGV2ZWxzEiIudHVyYm8ucmVzdWx0LnYxLkNodW5rTGV2ZWxzUmVzdWx0GiIudHVyYm8ucmVzdWx0LnYxLkNodW5rTGV2ZWxzUmVzdWx0IgASaQoWUm91bmRUcmlwRG9jdW1lbnRHcmFwaBIlLnR1cmJvLnJlc3VsdC52MS5Eb2N1bWVudEdyYXBoUmVxdWVzdBomLnR1cmJvLnJlc3VsdC52MS5Eb2N1bWVudEdyYXBoUmVzcG9uc2UiABJsChRJbnNwZWN0RG9jdW1lbnRHcmFwaBIsLnR1cmJvLnJlc3VsdC52MS5JbnNwZWN0RG9jdW1lbnRHcmFwaFJlcXVlc3QaJC50dXJiby5yZXN1bHQudjEuVHlwZWREb2N1bWVudFJlc3VsdCIAEmYKFlJvdW5kVHJpcFR5cGVkRG9jdW1lbnQSJC50dXJiby5yZXN1bHQudjEuVHlwZWREb2N1bWVudFJlc3VsdBokLnR1cmJvLnJlc3VsdC52MS5UeXBlZERvY3VtZW50UmVzdWx0IgAScwoVUHJvamVjdFNlYXJjaERvY3VtZW50Ei0udHVyYm8ucmVzdWx0LnYxLlByb2plY3RTZWFyY2hEb2N1bWVudFJlcXVlc3QaKS50dXJiby5yZXN1bHQudjEuU2VhcmNoRG9jdW1lbnRQcm9qZWN0aW9uIgAScwoZUm91bmRUcmlwU2VhcmNoUHJvamVjdGlvbhIpLnR1cmJvLnJlc3VsdC52MS5TZWFyY2hEb2N1bWVudFByb2plY3Rpb24aKS50dXJiby5yZXN1bHQudjEuU2VhcmNoRG9jdW1lbnRQcm9qZWN0aW9uIgASXQoMQW5hbHl6ZVF1ZXJ5EiQudHVyYm8ucmVzdWx0LnYxLkFuYWx5emVRdWVyeVJlcXVlc3QaJS50dXJiby5yZXN1bHQudjEuQW5hbHl6ZVF1ZXJ5UmVzcG9uc2UiABJnChVSb3VuZFRyaXBBbmFseXplUXVlcnkSJS50dXJiby5yZXN1bHQudjEuQW5hbHl6ZVF1ZXJ5UmVzcG9uc2UaJS50dXJiby5yZXN1bHQudjEuQW5hbHl6ZVF1ZXJ5UmVzcG9uc2UiABJvChJSZXJhbmtBbmRIaWdobGlnaHQSKi50dXJiby5yZXN1bHQudjEuUmVyYW5rQW5kSGlnaGxpZ2h0UmVxdWVzdBorLnR1cmJvLnJlc3VsdC52MS5SZXJhbmtBbmRIaWdobGlnaHRSZXNwb25zZSIAEnkKG1JvdW5kVHJpcFJlcmFua0FuZEhpZ2hsaWdodBIrLnR1cmJvLnJlc3VsdC52MS5SZXJhbmtBbmRIaWdobGlnaHRSZXNwb25zZRorLnR1cmJvLnJlc3VsdC52MS5SZXJhbmtBbmRIaWdobGlnaHRSZXNwb25zZSIAEmQKDUFuYWx5emVTdHJlYW0SJS50dXJiby5yZXN1bHQudjEuQW5hbHl6ZVN0cmVhbVJlcXVlc3QaJi50dXJiby5yZXN1bHQudjEuQW5hbHl6ZVN0cmVhbVJlc3BvbnNlIgAoATABEnMKGkFuYWx5emVEb2N1bWVudFByb2dyZXNzaXZlEicudHVyYm8ucmVzdWx0LnYxLkFuYWx5emVQaXBlbGluZVJlcXVlc3QaKC50dXJiby5yZXN1bHQudjEuQW5hbHl6ZVByb2dyZXNzaXZlRXZlbnQiADABEmoKFUluc3BlY3REb2N1bWVudFdpbmRvdxImLnR1cmJvLnJlc3VsdC52MS5Eb2N1bWVudFdpbmRvd1JlcXVlc3QaJy50dXJiby5yZXN1bHQudjEuRG9jdW1lbnRXaW5kb3dSZXNwb25zZSIAEmAKDVByb2plY3RDaHVua3MSJS50dXJiby5yZXN1bHQudjEuUHJvamVjdENodW5rc1JlcXVlc3QaJi50dXJiby5yZXN1bHQudjEuUHJvamVjdENodW5rc1Jlc3BvbnNlIgASbAoRTGlzdE91dHB1dEZvcm1hdHMSKS50dXJiby5yZXN1bHQudjEuTGlzdE91dHB1dEZvcm1hdHNSZXF1ZXN0GioudHVyYm8ucmVzdWx0LnYxLkxpc3RPdXRwdXRGb3JtYXRzUmVzcG9uc2UiABJjCg5Gb3JtYXREb2N1bWVudBImLnR1cmJvLnJlc3VsdC52MS5Gb3JtYXREb2N1bWVudFJlcXVlc3QaJy50dXJiby5yZXN1bHQudjEuRm9ybWF0RG9jdW1lbnRSZXNwb25zZSIAUABQAVACUANiBnByb3RvMw", [file_turbo_typed_annotations, file_turbo_search_projection, file_turbo_analyze_query, file_turbo_rerank_highlight, file_turbo_pii_policy]);
    AnalyzePipelineRequestSchema = /* @__PURE__ */ messageDesc(file_turbo_analysis, 42);
    AnalysisService = /* @__PURE__ */ serviceDesc(file_turbo_analysis, 0);
  }
});

// demo/web/src/keep.ts
function storable(tag, type) {
  const t = tag.toLowerCase();
  if (t === "textarea" || t === "select") return true;
  if (t !== "input") return false;
  return !["password", "file", "hidden", "submit", "button", "reset", "image"].includes(type.toLowerCase());
}
function stored(type, value, checked2) {
  return type === "checkbox" || type === "radio" ? checked2 ? "1" : "0" : value;
}
function recall(id) {
  try {
    return localStorage.getItem(PREFIX + id);
  } catch {
    return null;
  }
}
function remember(id, value) {
  if (resetting) return;
  try {
    localStorage.setItem(PREFIX + id, value);
  } catch {
  }
}
function forget(id) {
  try {
    localStorage.removeItem(PREFIX + id);
  } catch {
  }
}
function fields(panel) {
  return [...panel.querySelectorAll("input[id], textarea[id], select[id]")].filter((f) => storable(f.tagName, f.type) && !f.hasAttribute("data-unkept"));
}
function put(f, v) {
  if (f instanceof HTMLInputElement && (f.type === "checkbox" || f.type === "radio")) f.checked = v === "1";
  else if (f instanceof HTMLSelectElement) {
    if ([...f.options].some((o) => o.value === v)) f.value = v;
  } else f.value = v;
}
function restore(select5) {
  if (restored.has(select5) || !select5.closest(TABS.map((t) => `#tab-${t}`).join(", "))) return;
  const v = kept(select5.id, select5.hasAttribute("data-unkept"), select5.id ? recall(select5.id) : null, [...select5.options].map((o) => o.value));
  if (v === null) return;
  select5.value = v;
  restored.add(select5);
}
function kept(id, unkept, v, values) {
  return id !== "" && !unkept && offered(v, values) ? v : null;
}
function offered(v, values) {
  return v !== null && values.includes(v);
}
function onReset(tab, again) {
  resets.set(tab, [...resets.get(tab) ?? [], again]);
}
function reset(tab, panel) {
  resetting = true;
  try {
    for (const f of fields(panel)) {
      forget(f.id);
      if (f instanceof HTMLInputElement && (f.type === "checkbox" || f.type === "radio")) f.checked = f.defaultChecked;
      else if (f instanceof HTMLSelectElement) f.selectedIndex = Math.max(0, [...f.options].findIndex((o) => o.defaultSelected));
      else f.value = f.defaultValue;
      f.dispatchEvent(new Event("change", { bubbles: true }));
    }
    for (const again of resets.get(tab) ?? []) again();
  } finally {
    resetting = false;
  }
}
function init() {
  for (const tab of TABS) {
    const panel = document.getElementById(`tab-${tab}`);
    if (!panel) continue;
    for (const f of fields(panel)) {
      const v = recall(f.id);
      if (v !== null) put(f, v);
    }
    const keep = (ev) => {
      const f = ev.target;
      if (f.id && storable(f.tagName ?? "", f.type ?? "") && !f.hasAttribute("data-unkept")) remember(f.id, stored(f.type, f.value, f.checked === true));
    };
    panel.addEventListener("input", keep);
    panel.addEventListener("change", keep);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "reset";
    button.id = `${tab}-reset`;
    button.textContent = "Reset to sample";
    button.title = "Put this tab's inputs back to the sample and forget what was typed";
    button.addEventListener("click", () => reset(tab, panel));
    panel.querySelector(".box")?.append(button);
  }
}
function recallList(id) {
  const v = recall(id);
  return v === null ? null : v.split("\n").filter((x) => x.length);
}
function forgetOwn(id) {
  forget(id);
}
var PREFIX, TABS, restored, resetting, resets;
var init_keep = __esm({
  "demo/web/src/keep.ts"() {
    "use strict";
    PREFIX = "turbo-demo.input.";
    TABS = ["embed", "semantic", "analyze", "search", "vocabulary"];
    restored = /* @__PURE__ */ new WeakSet();
    resetting = false;
    resets = /* @__PURE__ */ new Map();
  }
});

// demo/web/src/dom.ts
function $(id) {
  const e = document.getElementById(id);
  if (!e) throw new Error(`no element #${id}`);
  return e;
}
function input(id) {
  return $(id);
}
function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === void 0) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v);
  }
  append(e, children);
  return e;
}
function append(e, children) {
  for (const c of children) {
    if (c === null || c === void 0 || c === false) continue;
    if (Array.isArray(c)) append(e, c);
    else e.append(c);
  }
}
function stat(value, key4) {
  return el("div", { class: "stat" }, el("div", { class: "v", text: value }), el("div", { class: "k", text: key4 }));
}
function table(head2, rows4, cls = "", none = "None.") {
  if (!rows4.length) return el("p", { class: "muted empty", text: none });
  return el(
    "table",
    { class: cls || void 0 },
    el("tr", {}, head2.map((h) => el("th", { text: h }))),
    rows4.map((r) => el("tr", {}, r.map((c) => el("td", {}, c))))
  );
}
function options(select5, values, labels, none = "") {
  const keep = select5.value;
  if (!values.length && none) return void select5.replaceChildren(el("option", { value: "", text: none }));
  select5.replaceChildren(...values.map((v, i) => el("option", { value: v, text: labels ? labels[i] : v })));
  if (values.includes(keep)) select5.value = keep;
  restore(select5);
}
function failure(x) {
  if (!x.details) return [x.text];
  return [x.text, " ", el("details", { class: "why" }, el("summary", { text: "details" }), el("code", { text: x.details }))];
}
function say(box6, what, kind = "") {
  if (typeof what === "string") {
    box6.textContent = what;
    box6.className = kind ? `note ${kind}` : "note";
    box6.hidden = what === "";
    return;
  }
  box6.replaceChildren();
  append(box6, failure(what));
  box6.className = what.text === "Cancelled." ? "note" : "note error";
  box6.hidden = false;
}
function sending(box6, what) {
  const bar4 = el("progress", { max: "1", value: "0", "aria-label": "Upload progress" });
  const line2 = el("span", {});
  box6.replaceChildren(line2, bar4);
  box6.className = "note busy upload";
  box6.hidden = false;
  return (sent2, total) => {
    bar4.max = Math.max(1, total);
    bar4.value = sent2;
    const share3 = total ? Math.floor(100 * sent2 / total) : 100;
    line2.textContent = sent2 < total ? `Uploading ${what}: ${size(sent2)} of ${size(total)} (${share3}%)` : `Sent ${size(total)} (${what}). The server is working on it\u2026`;
  };
}
function failed(x) {
  return el("p", { class: "error" }, failure(x));
}
function heatKey(what) {
  return el("p", { class: "heat-key muted" }, what, " ", el("span", { class: "ramp", role: "img", "aria-label": "colour scale from low to high" }, "low ", el("i", {}), " high"));
}
function reveal(box6) {
  if (!box6 || !matchMedia("(max-width: 820px)").matches) return () => {
  };
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const show4 = () => box6.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
  let moved = false;
  for (const ev of ["wheel", "touchmove", "keydown"]) {
    addEventListener(ev, () => moved = true, { once: true, passive: true });
  }
  show4();
  return () => {
    if (!moved) show4();
  };
}
function count(n2, noun, many = `${noun}s`) {
  return `${n2} ${n2 === 1 ? noun : many}`;
}
function size(n2) {
  const v = Number(n2);
  if (v < 1024) return `${v} B`;
  if (v < 1 << 20) return `${(v / 1024).toFixed(1)} KiB`;
  if (v < 1 << 30) return `${(v / (1 << 20)).toFixed(1)} MiB`;
  return `${(v / (1 << 30)).toFixed(2)} GiB`;
}
function elapsed(ms) {
  if (ms < 6e4) return `${(ms / 1e3).toFixed(1)} s`;
  const s2 = Math.floor(ms / 1e3);
  return `${Math.floor(s2 / 60)} min ${String(s2 % 60).padStart(2, "0")} s`;
}
function download(name, data, type) {
  const url = URL.createObjectURL(new Blob(data, { type }));
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1e4);
}
function after(s2, prefix2) {
  return s2.startsWith(prefix2) ? s2.slice(prefix2.length) : s2;
}
function lazy(details, render7) {
  let stale2 = true;
  details.addEventListener("toggle", () => {
    if (details.open && stale2) {
      stale2 = false;
      render7();
    }
  });
  return () => {
    stale2 = true;
    if (details.open) {
      stale2 = false;
      render7();
    }
  };
}
var init_dom = __esm({
  "demo/web/src/dom.ts"() {
    "use strict";
    init_keep();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/code.js
var Code;
var init_code = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/code.js"() {
    (function(Code2) {
      Code2[Code2["Canceled"] = 1] = "Canceled";
      Code2[Code2["Unknown"] = 2] = "Unknown";
      Code2[Code2["InvalidArgument"] = 3] = "InvalidArgument";
      Code2[Code2["DeadlineExceeded"] = 4] = "DeadlineExceeded";
      Code2[Code2["NotFound"] = 5] = "NotFound";
      Code2[Code2["AlreadyExists"] = 6] = "AlreadyExists";
      Code2[Code2["PermissionDenied"] = 7] = "PermissionDenied";
      Code2[Code2["ResourceExhausted"] = 8] = "ResourceExhausted";
      Code2[Code2["FailedPrecondition"] = 9] = "FailedPrecondition";
      Code2[Code2["Aborted"] = 10] = "Aborted";
      Code2[Code2["OutOfRange"] = 11] = "OutOfRange";
      Code2[Code2["Unimplemented"] = 12] = "Unimplemented";
      Code2[Code2["Internal"] = 13] = "Internal";
      Code2[Code2["Unavailable"] = 14] = "Unavailable";
      Code2[Code2["DataLoss"] = 15] = "DataLoss";
      Code2[Code2["Unauthenticated"] = 16] = "Unauthenticated";
    })(Code || (Code = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/types.js
var init_types2 = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/types.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/timestamp_pb.js
var init_timestamp_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/timestamp_pb.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/timestamp.js
var init_timestamp = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/timestamp.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/duration_pb.js
var init_duration_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/duration_pb.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/duration.js
var init_duration = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/duration.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/any_pb.js
var file_google_protobuf_any, AnySchema;
var init_any_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/any_pb.js"() {
    init_file();
    init_message2();
    file_google_protobuf_any = /* @__PURE__ */ fileDesc("Chlnb29nbGUvcHJvdG9idWYvYW55LnByb3RvEg9nb29nbGUucHJvdG9idWYiJgoDQW55EhAKCHR5cGVfdXJsGAEgASgJEg0KBXZhbHVlGAIgASgMQnYKE2NvbS5nb29nbGUucHJvdG9idWZCCEFueVByb3RvUAFaLGdvb2dsZS5nb2xhbmcub3JnL3Byb3RvYnVmL3R5cGVzL2tub3duL2FueXBiogIDR1BCqgIeR29vZ2xlLlByb3RvYnVmLldlbGxLbm93blR5cGVzYgZwcm90bzM");
    AnySchema = /* @__PURE__ */ messageDesc(file_google_protobuf_any, 0);
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/any.js
function anyPack(schema, message, into) {
  let ret = false;
  if (!into) {
    into = create(AnySchema);
    ret = true;
  }
  into.value = toBinary(schema, message);
  into.typeUrl = typeNameToUrl(message.$typeName);
  return ret ? into : void 0;
}
function anyIs(any, descOrTypeName) {
  if (any.typeUrl === "") {
    return false;
  }
  const want = typeof descOrTypeName == "string" ? descOrTypeName : descOrTypeName.typeName;
  const got = typeUrlToName(any.typeUrl);
  return want === got;
}
function anyUnpack(any, registryOrMessageDesc) {
  if (any.typeUrl === "") {
    return void 0;
  }
  const desc = registryOrMessageDesc.kind == "message" ? registryOrMessageDesc : registryOrMessageDesc.getMessage(typeUrlToName(any.typeUrl));
  if (!desc || !anyIs(any, desc)) {
    return void 0;
  }
  return fromBinary(desc, any.value);
}
function typeNameToUrl(name) {
  return `type.googleapis.com/${name}`;
}
function typeUrlToName(url) {
  const slash = url.lastIndexOf("/");
  const name = slash >= 0 ? url.substring(slash + 1) : url;
  if (!name.length) {
    throw new Error(`invalid type url: ${url}`);
  }
  return name;
}
var init_any = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/any.js"() {
    init_any_pb();
    init_create();
    init_to_binary();
    init_from_binary();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/source_context_pb.js
var init_source_context_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/source_context_pb.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/type_pb.js
var Field_Kind, Field_Cardinality, Syntax;
var init_type_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/type_pb.js"() {
    (function(Field_Kind2) {
      Field_Kind2[Field_Kind2["TYPE_UNKNOWN"] = 0] = "TYPE_UNKNOWN";
      Field_Kind2[Field_Kind2["TYPE_DOUBLE"] = 1] = "TYPE_DOUBLE";
      Field_Kind2[Field_Kind2["TYPE_FLOAT"] = 2] = "TYPE_FLOAT";
      Field_Kind2[Field_Kind2["TYPE_INT64"] = 3] = "TYPE_INT64";
      Field_Kind2[Field_Kind2["TYPE_UINT64"] = 4] = "TYPE_UINT64";
      Field_Kind2[Field_Kind2["TYPE_INT32"] = 5] = "TYPE_INT32";
      Field_Kind2[Field_Kind2["TYPE_FIXED64"] = 6] = "TYPE_FIXED64";
      Field_Kind2[Field_Kind2["TYPE_FIXED32"] = 7] = "TYPE_FIXED32";
      Field_Kind2[Field_Kind2["TYPE_BOOL"] = 8] = "TYPE_BOOL";
      Field_Kind2[Field_Kind2["TYPE_STRING"] = 9] = "TYPE_STRING";
      Field_Kind2[Field_Kind2["TYPE_GROUP"] = 10] = "TYPE_GROUP";
      Field_Kind2[Field_Kind2["TYPE_MESSAGE"] = 11] = "TYPE_MESSAGE";
      Field_Kind2[Field_Kind2["TYPE_BYTES"] = 12] = "TYPE_BYTES";
      Field_Kind2[Field_Kind2["TYPE_UINT32"] = 13] = "TYPE_UINT32";
      Field_Kind2[Field_Kind2["TYPE_ENUM"] = 14] = "TYPE_ENUM";
      Field_Kind2[Field_Kind2["TYPE_SFIXED32"] = 15] = "TYPE_SFIXED32";
      Field_Kind2[Field_Kind2["TYPE_SFIXED64"] = 16] = "TYPE_SFIXED64";
      Field_Kind2[Field_Kind2["TYPE_SINT32"] = 17] = "TYPE_SINT32";
      Field_Kind2[Field_Kind2["TYPE_SINT64"] = 18] = "TYPE_SINT64";
    })(Field_Kind || (Field_Kind = {}));
    (function(Field_Cardinality2) {
      Field_Cardinality2[Field_Cardinality2["UNKNOWN"] = 0] = "UNKNOWN";
      Field_Cardinality2[Field_Cardinality2["OPTIONAL"] = 1] = "OPTIONAL";
      Field_Cardinality2[Field_Cardinality2["REQUIRED"] = 2] = "REQUIRED";
      Field_Cardinality2[Field_Cardinality2["REPEATED"] = 3] = "REPEATED";
    })(Field_Cardinality || (Field_Cardinality = {}));
    (function(Syntax2) {
      Syntax2[Syntax2["PROTO2"] = 0] = "PROTO2";
      Syntax2[Syntax2["PROTO3"] = 1] = "PROTO3";
      Syntax2[Syntax2["EDITIONS"] = 2] = "EDITIONS";
    })(Syntax || (Syntax = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/api_pb.js
var init_api_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/api_pb.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/cpp_features_pb.js
var CppFeatures_StringType, CppFeatures_RepeatedType;
var init_cpp_features_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/cpp_features_pb.js"() {
    (function(CppFeatures_StringType2) {
      CppFeatures_StringType2[CppFeatures_StringType2["STRING_TYPE_UNKNOWN"] = 0] = "STRING_TYPE_UNKNOWN";
      CppFeatures_StringType2[CppFeatures_StringType2["VIEW"] = 1] = "VIEW";
      CppFeatures_StringType2[CppFeatures_StringType2["CORD"] = 2] = "CORD";
      CppFeatures_StringType2[CppFeatures_StringType2["STRING"] = 3] = "STRING";
    })(CppFeatures_StringType || (CppFeatures_StringType = {}));
    (function(CppFeatures_RepeatedType2) {
      CppFeatures_RepeatedType2[CppFeatures_RepeatedType2["REPEATED_TYPE_UNKNOWN"] = 0] = "REPEATED_TYPE_UNKNOWN";
      CppFeatures_RepeatedType2[CppFeatures_RepeatedType2["LEGACY"] = 1] = "LEGACY";
      CppFeatures_RepeatedType2[CppFeatures_RepeatedType2["PROXY"] = 2] = "PROXY";
    })(CppFeatures_RepeatedType || (CppFeatures_RepeatedType = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/empty_pb.js
var init_empty_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/empty_pb.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/field_mask_pb.js
var init_field_mask_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/field_mask_pb.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/go_features_pb.js
var GoFeatures_OptimizeModeFeature_OptimizeMode, GoFeatures_APILevel, GoFeatures_StripEnumPrefix;
var init_go_features_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/go_features_pb.js"() {
    (function(GoFeatures_OptimizeModeFeature_OptimizeMode2) {
      GoFeatures_OptimizeModeFeature_OptimizeMode2[GoFeatures_OptimizeModeFeature_OptimizeMode2["OPTIMIZE_MODE_UNSPECIFIED"] = 0] = "OPTIMIZE_MODE_UNSPECIFIED";
      GoFeatures_OptimizeModeFeature_OptimizeMode2[GoFeatures_OptimizeModeFeature_OptimizeMode2["SPEED"] = 1] = "SPEED";
      GoFeatures_OptimizeModeFeature_OptimizeMode2[GoFeatures_OptimizeModeFeature_OptimizeMode2["CODE_SIZE"] = 2] = "CODE_SIZE";
    })(GoFeatures_OptimizeModeFeature_OptimizeMode || (GoFeatures_OptimizeModeFeature_OptimizeMode = {}));
    (function(GoFeatures_APILevel2) {
      GoFeatures_APILevel2[GoFeatures_APILevel2["API_LEVEL_UNSPECIFIED"] = 0] = "API_LEVEL_UNSPECIFIED";
      GoFeatures_APILevel2[GoFeatures_APILevel2["API_OPEN"] = 1] = "API_OPEN";
      GoFeatures_APILevel2[GoFeatures_APILevel2["API_HYBRID"] = 2] = "API_HYBRID";
      GoFeatures_APILevel2[GoFeatures_APILevel2["API_OPAQUE"] = 3] = "API_OPAQUE";
    })(GoFeatures_APILevel || (GoFeatures_APILevel = {}));
    (function(GoFeatures_StripEnumPrefix2) {
      GoFeatures_StripEnumPrefix2[GoFeatures_StripEnumPrefix2["UNSPECIFIED"] = 0] = "UNSPECIFIED";
      GoFeatures_StripEnumPrefix2[GoFeatures_StripEnumPrefix2["KEEP"] = 1] = "KEEP";
      GoFeatures_StripEnumPrefix2[GoFeatures_StripEnumPrefix2["GENERATE_BOTH"] = 2] = "GENERATE_BOTH";
      GoFeatures_StripEnumPrefix2[GoFeatures_StripEnumPrefix2["STRIP"] = 3] = "STRIP";
    })(GoFeatures_StripEnumPrefix || (GoFeatures_StripEnumPrefix = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/java_features_pb.js
var JavaFeatures_NestInFileClassFeature_NestInFileClass, JavaFeatures_Utf8Validation;
var init_java_features_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/java_features_pb.js"() {
    (function(JavaFeatures_NestInFileClassFeature_NestInFileClass2) {
      JavaFeatures_NestInFileClassFeature_NestInFileClass2[JavaFeatures_NestInFileClassFeature_NestInFileClass2["NEST_IN_FILE_CLASS_UNKNOWN"] = 0] = "NEST_IN_FILE_CLASS_UNKNOWN";
      JavaFeatures_NestInFileClassFeature_NestInFileClass2[JavaFeatures_NestInFileClassFeature_NestInFileClass2["NO"] = 1] = "NO";
      JavaFeatures_NestInFileClassFeature_NestInFileClass2[JavaFeatures_NestInFileClassFeature_NestInFileClass2["YES"] = 2] = "YES";
      JavaFeatures_NestInFileClassFeature_NestInFileClass2[JavaFeatures_NestInFileClassFeature_NestInFileClass2["LEGACY"] = 3] = "LEGACY";
    })(JavaFeatures_NestInFileClassFeature_NestInFileClass || (JavaFeatures_NestInFileClassFeature_NestInFileClass = {}));
    (function(JavaFeatures_Utf8Validation2) {
      JavaFeatures_Utf8Validation2[JavaFeatures_Utf8Validation2["UTF8_VALIDATION_UNKNOWN"] = 0] = "UTF8_VALIDATION_UNKNOWN";
      JavaFeatures_Utf8Validation2[JavaFeatures_Utf8Validation2["DEFAULT"] = 1] = "DEFAULT";
      JavaFeatures_Utf8Validation2[JavaFeatures_Utf8Validation2["VERIFY"] = 2] = "VERIFY";
    })(JavaFeatures_Utf8Validation || (JavaFeatures_Utf8Validation = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/struct_pb.js
var file_google_protobuf_struct, StructSchema, ValueSchema, ListValueSchema, NullValue;
var init_struct_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/struct_pb.js"() {
    init_file();
    init_message2();
    file_google_protobuf_struct = /* @__PURE__ */ fileDesc("Chxnb29nbGUvcHJvdG9idWYvc3RydWN0LnByb3RvEg9nb29nbGUucHJvdG9idWYihAEKBlN0cnVjdBIzCgZmaWVsZHMYASADKAsyIy5nb29nbGUucHJvdG9idWYuU3RydWN0LkZpZWxkc0VudHJ5GkUKC0ZpZWxkc0VudHJ5EgsKA2tleRgBIAEoCRIlCgV2YWx1ZRgCIAEoCzIWLmdvb2dsZS5wcm90b2J1Zi5WYWx1ZToCOAEi6gEKBVZhbHVlEjAKCm51bGxfdmFsdWUYASABKA4yGi5nb29nbGUucHJvdG9idWYuTnVsbFZhbHVlSAASFgoMbnVtYmVyX3ZhbHVlGAIgASgBSAASFgoMc3RyaW5nX3ZhbHVlGAMgASgJSAASFAoKYm9vbF92YWx1ZRgEIAEoCEgAEi8KDHN0cnVjdF92YWx1ZRgFIAEoCzIXLmdvb2dsZS5wcm90b2J1Zi5TdHJ1Y3RIABIwCgpsaXN0X3ZhbHVlGAYgASgLMhouZ29vZ2xlLnByb3RvYnVmLkxpc3RWYWx1ZUgAQgYKBGtpbmQiMwoJTGlzdFZhbHVlEiYKBnZhbHVlcxgBIAMoCzIWLmdvb2dsZS5wcm90b2J1Zi5WYWx1ZSobCglOdWxsVmFsdWUSDgoKTlVMTF9WQUxVRRAAQn8KE2NvbS5nb29nbGUucHJvdG9idWZCC1N0cnVjdFByb3RvUAFaL2dvb2dsZS5nb2xhbmcub3JnL3Byb3RvYnVmL3R5cGVzL2tub3duL3N0cnVjdHBi+AEBogIDR1BCqgIeR29vZ2xlLlByb3RvYnVmLldlbGxLbm93blR5cGVzYgZwcm90bzM");
    StructSchema = /* @__PURE__ */ messageDesc(file_google_protobuf_struct, 0);
    ValueSchema = /* @__PURE__ */ messageDesc(file_google_protobuf_struct, 1);
    ListValueSchema = /* @__PURE__ */ messageDesc(file_google_protobuf_struct, 2);
    (function(NullValue2) {
      NullValue2[NullValue2["NULL_VALUE"] = 0] = "NULL_VALUE";
    })(NullValue || (NullValue = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/wrappers_pb.js
var init_wrappers_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/wrappers_pb.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/compiler/plugin_pb.js
var CodeGeneratorResponse_Feature;
var init_plugin_pb = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/compiler/plugin_pb.js"() {
    (function(CodeGeneratorResponse_Feature2) {
      CodeGeneratorResponse_Feature2[CodeGeneratorResponse_Feature2["NONE"] = 0] = "NONE";
      CodeGeneratorResponse_Feature2[CodeGeneratorResponse_Feature2["PROTO3_OPTIONAL"] = 1] = "PROTO3_OPTIONAL";
      CodeGeneratorResponse_Feature2[CodeGeneratorResponse_Feature2["SUPPORTS_EDITIONS"] = 2] = "SUPPORTS_EDITIONS";
    })(CodeGeneratorResponse_Feature || (CodeGeneratorResponse_Feature = {}));
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/index.js
var init_wkt = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/index.js"() {
    init_timestamp();
    init_duration();
    init_any();
    init_wrappers();
    init_any_pb();
    init_api_pb();
    init_cpp_features_pb();
    init_descriptor_pb();
    init_duration_pb();
    init_empty_pb();
    init_field_mask_pb();
    init_go_features_pb();
    init_java_features_pb();
    init_source_context_pb();
    init_struct_pb();
    init_timestamp_pb();
    init_type_pb();
    init_wrappers_pb();
    init_plugin_pb();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/extensions.js
function getExtension(message, extension, options2) {
  assertExtendee(extension, message);
  const ufs = filterUnknownFields(message.$unknown, extension);
  const [container, field3, get] = createExtensionContainer(extension);
  const ctx = makeReadContext(options2);
  for (const uf of ufs) {
    readField(container, new BinaryReader(uf.data), field3, uf.wireType, ctx);
  }
  return get();
}
function setExtension(message, extension, value) {
  var _a;
  assertExtendee(extension, message);
  const ufs = ((_a = message.$unknown) !== null && _a !== void 0 ? _a : []).filter((uf) => uf.no !== extension.number);
  const [container, field3] = createExtensionContainer(extension, value);
  const writer = new BinaryWriter();
  writeField(writer, { writeUnknownFields: true }, container, field3);
  const reader = new BinaryReader(writer.finish());
  while (reader.pos < reader.len) {
    const [no, wireType] = reader.tag();
    const data = reader.skip(wireType, no);
    ufs.push({ no, wireType, data });
  }
  message.$unknown = ufs;
}
function filterUnknownFields(unknownFields, extension) {
  if (unknownFields === void 0)
    return [];
  if (extension.fieldKind === "enum" || extension.fieldKind === "scalar") {
    for (let i = unknownFields.length - 1; i >= 0; --i) {
      if (unknownFields[i].no == extension.number) {
        return [unknownFields[i]];
      }
    }
    return [];
  }
  return unknownFields.filter((uf) => uf.no === extension.number);
}
function createExtensionContainer(extension, value) {
  const localName = extension.typeName;
  const field3 = Object.assign(Object.assign({}, extension), { kind: "field", parent: extension.extendee, localName });
  const desc = Object.assign(Object.assign({}, extension.extendee), { fields: [field3], members: [field3], oneofs: [] });
  const container = create(desc, value !== void 0 ? { [localName]: value } : void 0);
  return [
    reflect(desc, container),
    field3,
    () => {
      const value2 = container[localName];
      if (value2 === void 0) {
        const desc2 = extension.message;
        if (isWrapperDesc(desc2)) {
          return scalarZeroValue(desc2.fields[0].scalar, desc2.fields[0].longAsString);
        }
        return create(desc2);
      }
      return value2;
    }
  ];
}
function assertExtendee(extension, message) {
  if (extension.extendee.typeName != message.$typeName) {
    throw new Error(`extension ${extension.typeName} can only be applied to message ${extension.extendee.typeName}`);
  }
}
var init_extensions = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/extensions.js"() {
    init_create();
    init_from_binary();
    init_reflect();
    init_scalar();
    init_to_binary();
    init_binary_encoding();
    init_wrappers();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/equals.js
var init_equals = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/equals.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/json.js
var timestampMsMin, timestampMsMax, durationSecondsMin, durationSecondsMax;
var init_json = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wkt/json.js"() {
    timestampMsMin = /* @__PURE__ */ Date.parse("0001-01-01T00:00:00Z");
    timestampMsMax = /* @__PURE__ */ Date.parse("9999-12-31T23:59:59Z");
    durationSecondsMin = -315576e6;
    durationSecondsMax = 315576e6;
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/size-delimited.js
var defaultReadMaxBytes;
var init_size_delimited = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/size-delimited.js"() {
    defaultReadMaxBytes = 64 * 1024 * 1024;
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/index.js
var init_wire = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/wire/index.js"() {
    init_binary_encoding();
    init_base64_encoding();
    init_text_format();
    init_size_delimited();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/to-json.js
function makeWriteOptions2(options2) {
  return options2 ? Object.assign(Object.assign({}, jsonWriteDefaults), options2) : jsonWriteDefaults;
}
function toJson(schema, message, options2) {
  return compiledWriter2(schema)(makeWriteOptions2(options2), message);
}
function toJsonString(schema, message, options2) {
  var _a;
  const jsonValue = toJson(schema, message, options2);
  return JSON.stringify(jsonValue, null, (_a = options2 === null || options2 === void 0 ? void 0 : options2.prettySpaces) !== null && _a !== void 0 ? _a : 0);
}
function compiledWriter2(desc) {
  let compiled = compiledWriters2.get(desc);
  if (compiled === void 0) {
    compiled = compileMessage3(desc);
  }
  return compiled;
}
function compileMessage3(desc) {
  const typeName = desc.typeName;
  const writeWkt = compileWkt(desc);
  if (writeWkt !== void 0) {
    const foreignField2 = desc.fields[0];
    const compiledWriter4 = (opts, message) => {
      if (message.$typeName !== typeName && foreignField2 !== void 0) {
        throw new FieldError(foreignField2, `cannot use ${foreignField2} with message ${message.$typeName}`, "ForeignFieldError");
      }
      return writeWkt(opts, message);
    };
    compiledWriters2.set(desc, compiledWriter4);
    return compiledWriter4;
  }
  const sortedFields = desc.fields.concat().sort((a, b) => a.number - b.number);
  const foreignField = sortedFields[0];
  const fieldWriters = [];
  const compiledWriter3 = (opts, message) => {
    if (message.$typeName !== typeName && foreignField !== void 0) {
      throw new FieldError(foreignField, `cannot use ${foreignField} with message ${message.$typeName}`, "ForeignFieldError");
    }
    const json = {};
    for (let i = 0; i < fieldWriters.length; i++) {
      fieldWriters[i](opts, message, json);
    }
    if (opts.registry) {
      writeExtensions(json, opts, opts.registry, message, desc);
    }
    return json;
  };
  compiledWriters2.set(desc, compiledWriter3);
  for (const field3 of sortedFields) {
    const writeField2 = compileField2(field3);
    fieldWriters.push(field3.jsonName === "__proto__" || field3.name === "__proto__" ? writeOwnKeys(writeField2) : writeField2);
  }
  return compiledWriter3;
}
function writeOwnKeys(writeField2) {
  return (opts, message, json) => {
    const tmp = /* @__PURE__ */ Object.create(null);
    writeField2(opts, message, tmp);
    for (const key4 of Object.keys(tmp)) {
      setOwn(json, key4, tmp[key4]);
    }
  };
}
function compileWkt(desc) {
  if (!desc.typeName.startsWith("google.protobuf.")) {
    return void 0;
  }
  switch (desc.typeName) {
    case "google.protobuf.Any":
      return (opts, message) => anyToJson(message, opts);
    case "google.protobuf.Timestamp":
      return (opts, message) => timestampToJson(message);
    case "google.protobuf.Duration":
      return (opts, message) => durationToJson(message);
    case "google.protobuf.FieldMask":
      return (opts, message) => fieldMaskToJson(message);
    case "google.protobuf.Struct":
      return (opts, message) => structToJson(message);
    case "google.protobuf.Value":
      return (opts, message) => valueToJson(message);
    case "google.protobuf.ListValue":
      return (opts, message) => listValueToJson(message);
    default:
      if (isWrapperDesc(desc)) {
        const valueField = desc.fields[0];
        const localName = valueField.localName;
        const zero = scalarZeroValue(valueField.scalar, false);
        const writeScalar = compileScalarValue2(valueField);
        return (opts, message) => {
          const value = message[localName];
          return writeScalar(opts, value === void 0 ? zero : value);
        };
      }
      return void 0;
  }
}
function compileField2(field3) {
  switch (field3.fieldKind) {
    case "scalar":
    case "enum":
    case "message":
      return compileSingularField2(field3);
    case "list":
    case "map": {
      const writeValue = field3.fieldKind == "list" ? compileListValue(field3) : compileMapValue(field3);
      const protoName = field3.name;
      const jsonKey = field3.jsonName;
      const localName = field3.localName;
      return (opts, message, json) => {
        const value = writeValue(opts, message[localName]);
        if (value !== void 0) {
          json[opts.useProtoFieldName ? protoName : jsonKey] = value;
        }
      };
    }
  }
}
function compileSingularField2(field3) {
  const writeValue = compileSingularValue2(field3);
  const protoName = field3.name;
  const jsonKey = field3.jsonName;
  const localName = field3.localName;
  if (field3.oneof) {
    const oneofLocalName = field3.oneof.localName;
    return (opts, message, json) => {
      const oneof = message[oneofLocalName];
      if (oneof.case === localName) {
        json[opts.useProtoFieldName ? protoName : jsonKey] = writeValue(opts, oneof.value);
      }
    };
  }
  if (field3.presence != IMPLICIT5) {
    const requiredError = field3.presence == LEGACY_REQUIRED3 ? `cannot encode ${field3} to JSON: required field not set` : void 0;
    return (opts, message, json) => {
      const value = message[localName];
      if (value !== void 0 && Object.prototype.hasOwnProperty.call(message, localName)) {
        json[opts.useProtoFieldName ? protoName : jsonKey] = writeValue(opts, value);
      } else if (requiredError !== void 0) {
        throw new Error(requiredError);
      }
    };
  }
  if (field3.fieldKind == "enum") {
    const zero = field3.enum.values[0].number;
    return (opts, message, json) => {
      const value = message[localName];
      if (value !== zero || opts.alwaysEmitImplicit) {
        json[opts.useProtoFieldName ? protoName : jsonKey] = writeValue(opts, value);
      }
    };
  }
  switch (field3.scalar) {
    case ScalarType.BOOL:
      return (opts, message, json) => {
        const value = message[localName];
        if (value !== false || opts.alwaysEmitImplicit) {
          json[opts.useProtoFieldName ? protoName : jsonKey] = writeValue(opts, value);
        }
      };
    case ScalarType.STRING:
      return (opts, message, json) => {
        const value = message[localName];
        if (value !== "" || opts.alwaysEmitImplicit) {
          json[opts.useProtoFieldName ? protoName : jsonKey] = writeValue(opts, value);
        }
      };
    case ScalarType.BYTES:
      return (opts, message, json) => {
        const value = message[localName];
        if (!(value instanceof Uint8Array) || value.byteLength > 0 || opts.alwaysEmitImplicit) {
          json[opts.useProtoFieldName ? protoName : jsonKey] = writeValue(opts, value);
        }
      };
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      return (opts, message, json) => {
        const value = message[localName];
        if (!Object.is(value, 0) || opts.alwaysEmitImplicit) {
          json[opts.useProtoFieldName ? protoName : jsonKey] = writeValue(opts, value);
        }
      };
    default:
      return (opts, message, json) => {
        const value = message[localName];
        if (value != 0 || opts.alwaysEmitImplicit) {
          json[opts.useProtoFieldName ? protoName : jsonKey] = writeValue(opts, value);
        }
      };
  }
}
function compileFieldValue(field3) {
  switch (field3.fieldKind) {
    case "scalar":
    case "enum":
    case "message":
      return compileSingularValue2(field3);
    case "list":
      return compileListValue(field3);
    case "map":
      return compileMapValue(field3);
  }
}
function compileSingularValue2(field3) {
  switch (field3.fieldKind) {
    case "scalar":
      return compileScalarValue2(field3);
    case "enum":
      return compileEnumValue(field3);
    case "message":
      return compileMessageValue(field3);
  }
}
function compileMessageValue(field3) {
  const { toMessage } = localMessageMapper(field3);
  const writeMessage = compiledWriter2(field3.message);
  return (opts, value) => writeMessage(opts, toMessage(value));
}
function compileListValue(field3) {
  const writeItem = compileListItemValue(field3);
  return (opts, value) => {
    const items = value;
    if (items.length == 0 && !opts.alwaysEmitImplicit) {
      return void 0;
    }
    const jsonArray = [];
    for (let i = 0; i < items.length; i++) {
      jsonArray.push(writeItem(opts, items[i]));
    }
    return jsonArray;
  };
}
function compileListItemValue(field3) {
  switch (field3.listKind) {
    case "scalar":
      return compileScalarValue2(field3);
    case "enum":
      return compileEnumValue(field3);
    case "message":
      return compileMessageValue(field3);
  }
}
function compileMapValue(field3) {
  const writeMapValue = compileMapEntryValue(field3);
  return (opts, value) => {
    const record = value;
    const keys = Object.keys(record);
    if (keys.length == 0 && !opts.alwaysEmitImplicit) {
      return void 0;
    }
    const jsonObject = {};
    for (let i = 0; i < keys.length; i++) {
      const key4 = keys[i];
      setOwn(jsonObject, key4, writeMapValue(opts, record[key4]));
    }
    return jsonObject;
  };
}
function compileMapEntryValue(field3) {
  switch (field3.mapKind) {
    case "scalar":
      return compileScalarValue2(field3);
    case "enum":
      return compileEnumValue(field3);
    case "message":
      return compileMessageValue(field3);
  }
}
function compileEnumValue(field3) {
  const desc = field3.enum;
  if (desc.typeName == "google.protobuf.NullValue") {
    return (opts, value) => {
      if (typeof value != "number") {
        throw errorEnumValue(desc, value);
      }
      return null;
    };
  }
  return (opts, value) => {
    var _a, _b;
    if (typeof value != "number") {
      throw errorEnumValue(desc, value);
    }
    if (opts.enumAsInteger) {
      return value;
    }
    return (_b = (_a = desc.value[value]) === null || _a === void 0 ? void 0 : _a.jsonName) !== null && _b !== void 0 ? _b : value;
  };
}
function errorEnumValue(desc, value) {
  return new Error(`cannot encode ${desc} to JSON: expected number, got ${formatVal(value)}`);
}
function compileScalarValue2(field3) {
  switch (field3.scalar) {
    // int32, fixed32, uint32: JSON value will be a decimal number. Either numbers or strings are accepted.
    case ScalarType.INT32:
    case ScalarType.SFIXED32:
    case ScalarType.SINT32:
    case ScalarType.FIXED32:
    case ScalarType.UINT32:
      return (opts, value) => {
        if (typeof value != "number") {
          throw errorScalarValue(field3, value);
        }
        return value;
      };
    // float, double: JSON value will be a number or one of the special string values "NaN", "Infinity", and "-Infinity".
    // Either numbers or strings are accepted. Exponent notation is also accepted.
    case ScalarType.FLOAT:
    case ScalarType.DOUBLE:
      return (opts, value) => {
        if (typeof value != "number") {
          throw errorScalarValue(field3, value);
        }
        if (Number.isNaN(value))
          return "NaN";
        if (value === Number.POSITIVE_INFINITY)
          return "Infinity";
        if (value === Number.NEGATIVE_INFINITY)
          return "-Infinity";
        return value;
      };
    // string:
    case ScalarType.STRING:
      return (opts, value) => {
        if (typeof value != "string") {
          throw errorScalarValue(field3, value);
        }
        return value;
      };
    // bool:
    case ScalarType.BOOL:
      return (opts, value) => {
        if (typeof value != "boolean") {
          throw errorScalarValue(field3, value);
        }
        return value;
      };
    // JSON value will be a decimal string. Either numbers or strings are accepted.
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      return (opts, value) => {
        if (typeof value == "bigint" || typeof value == "string" || typeof value == "number" && Number.isInteger(value)) {
          return value.toString();
        }
        throw errorScalarValue(field3, value);
      };
    // bytes: JSON value will be the data encoded as a string using standard base64 encoding with paddings.
    // Either standard or URL-safe base64 encoding with/without paddings are accepted.
    case ScalarType.BYTES:
      return (opts, value) => {
        if (value instanceof Uint8Array) {
          return base64Encode(value);
        }
        throw errorScalarValue(field3, value);
      };
  }
}
function errorScalarValue(field3, value) {
  var _a;
  return new Error(`cannot encode ${field3} to JSON: ${(_a = checkField(field3, value)) === null || _a === void 0 ? void 0 : _a.message}`);
}
function writeExtensions(json, opts, registry, message, desc) {
  const unknown = message.$unknown;
  if (unknown === void 0) {
    return;
  }
  const tagSeen = /* @__PURE__ */ new Set();
  for (let i = 0; i < unknown.length; i++) {
    const { no } = unknown[i];
    if (!tagSeen.has(no)) {
      tagSeen.add(no);
      const extension = registry.getExtensionFor(desc, no);
      if (!extension) {
        continue;
      }
      const value = getExtension(message, extension);
      const [container, field3] = createExtensionContainer(extension, value);
      const local = container[unsafeLocal];
      const jsonValue = compileFieldValue(field3)(opts, local[field3.localName]);
      if (jsonValue !== void 0) {
        json[extension.jsonName] = jsonValue;
      }
    }
  }
}
function anyToJson(val, opts) {
  if (val.typeUrl === "") {
    return {};
  }
  const { registry } = opts;
  let message;
  let desc;
  if (registry) {
    message = anyUnpack(val, registry);
    if (message) {
      desc = registry.getMessage(message.$typeName);
    }
  }
  if (!desc || !message) {
    throw new Error(`cannot encode message ${val.$typeName} to JSON: "${val.typeUrl}" is not in the type registry`);
  }
  const json = hasCustomJsonRepresentation(desc) ? {
    value: compiledWriter2(desc)(opts, message)
  } : compiledWriter2(desc)(opts, message);
  json["@type"] = val.typeUrl;
  return json;
}
function durationToJson(val) {
  const seconds = Number(val.seconds);
  const nanos = val.nanos;
  if (seconds > durationSecondsMax || seconds < durationSecondsMin) {
    throw new Error(`cannot encode message ${val.$typeName} to JSON: value out of range`);
  }
  if (seconds > 0 && nanos < 0 || seconds < 0 && nanos > 0) {
    throw new Error(`cannot encode message ${val.$typeName} to JSON: nanos sign must match seconds sign`);
  }
  let text = val.seconds.toString();
  if (nanos !== 0) {
    let nanosStr = Math.abs(nanos).toString();
    nanosStr = "0".repeat(9 - nanosStr.length) + nanosStr;
    if (nanosStr.substring(3) === "000000") {
      nanosStr = nanosStr.substring(0, 3);
    } else if (nanosStr.substring(6) === "000") {
      nanosStr = nanosStr.substring(0, 6);
    }
    text += "." + nanosStr;
    if (nanos < 0 && seconds == 0) {
      text = "-" + text;
    }
  }
  return text + "s";
}
function fieldMaskToJson(val) {
  return val.paths.map((p) => {
    if (protoSnakeCase(protoCamelCase(p)) !== p) {
      throw new Error(`cannot encode message ${val.$typeName} to JSON: lowerCamelCase of path name "${p}" is irreversible`);
    }
    return protoCamelCase(p);
  }).join(",");
}
function structToJson(val) {
  const json = {};
  const keys = Object.keys(val.fields);
  for (let i = 0; i < keys.length; i++) {
    const key4 = keys[i];
    setOwn(json, key4, valueToJson(val.fields[key4]));
  }
  return json;
}
function valueToJson(val) {
  switch (val.kind.case) {
    case "nullValue":
      return null;
    case "numberValue":
      if (!Number.isFinite(val.kind.value)) {
        throw new Error(`${val.$typeName} cannot be NaN or Infinity`);
      }
      return val.kind.value;
    case "boolValue":
      return val.kind.value;
    case "stringValue":
      return val.kind.value;
    case "structValue":
      return structToJson(val.kind.value);
    case "listValue":
      return listValueToJson(val.kind.value);
    default:
      throw new Error(`${val.$typeName} must have a value`);
  }
}
function listValueToJson(val) {
  return val.values.map(valueToJson);
}
function timestampToJson(val) {
  const ms = Number(val.seconds) * 1e3;
  if (ms < timestampMsMin || ms > timestampMsMax) {
    throw new Error(`cannot encode message ${val.$typeName} to JSON: must be from 0001-01-01T00:00:00Z to 9999-12-31T23:59:59Z inclusive`);
  }
  if (val.nanos < 0) {
    throw new Error(`cannot encode message ${val.$typeName} to JSON: nanos must not be negative`);
  }
  if (val.nanos > 999999999) {
    throw new Error(`cannot encode message ${val.$typeName} to JSON: nanos must not be greater than 99999999`);
  }
  let z = "Z";
  if (val.nanos > 0) {
    const nanosStr = (val.nanos + 1e9).toString().substring(1);
    if (nanosStr.substring(3) === "000000") {
      z = "." + nanosStr.substring(0, 3) + "Z";
    } else if (nanosStr.substring(6) === "000") {
      z = "." + nanosStr.substring(0, 6) + "Z";
    } else {
      z = "." + nanosStr + "Z";
    }
  }
  return new Date(ms).toISOString().replace(".000Z", z);
}
var LEGACY_REQUIRED3, IMPLICIT5, jsonWriteDefaults, compiledWriters2;
var init_to_json = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/to-json.js"() {
    init_descriptors();
    init_names();
    init_wkt();
    init_wrappers();
    init_json();
    init_wire();
    init_extensions();
    init_reflect_check();
    init_error();
    init_unsafe();
    init_scalar();
    init_message();
    LEGACY_REQUIRED3 = 3;
    IMPLICIT5 = 2;
    jsonWriteDefaults = {
      alwaysEmitImplicit: false,
      enumAsInteger: false,
      useProtoFieldName: false
    };
    compiledWriters2 = /* @__PURE__ */ new WeakMap();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/from-json.js
function makeReadContext2(options2) {
  return Object.assign(Object.assign({ ignoreUnknownFields: false, recursionLimit: 100 }, options2), { depth: 0 });
}
function fromJsonString(schema, json, options2) {
  return fromJson(schema, parseJsonString(json, schema.typeName), options2);
}
function fromJson(schema, json, options2) {
  const message = create(schema);
  readMessage(schema, message, json, options2);
  return message;
}
function readMessage(schema, message, json, options2) {
  try {
    compiledReader2(schema)(message, json, makeReadContext2(options2));
  } catch (e) {
    if (isFieldError(e)) {
      throw new Error(`cannot decode ${e.field()} from JSON: ${e.message}`, {
        cause: e
      });
    }
    throw e;
  }
}
function compiledReader2(desc) {
  let compiled = compiledReaders2.get(desc);
  if (compiled === void 0) {
    compiled = compileMessage4(desc);
  }
  return compiled;
}
function compileMessage4(desc) {
  const descString = String(desc);
  const readWkt = compileWkt2(desc);
  if (readWkt !== void 0) {
    const compiled2 = (message, json, ctx) => {
      if (++ctx.depth > ctx.recursionLimit) {
        throw new Error(`cannot decode ${descString} from JSON: maximum recursion depth of ${ctx.recursionLimit} reached`);
      }
      readWkt(message, json, ctx);
      ctx.depth--;
    };
    compiledReaders2.set(desc, compiled2);
    return compiled2;
  }
  const typeName = desc.typeName;
  const fieldsByJsonKey = /* @__PURE__ */ new Map();
  const compiled = (message, json, ctx) => {
    var _a;
    if (++ctx.depth > ctx.recursionLimit) {
      throw new Error(`cannot decode ${descString} from JSON: maximum recursion depth of ${ctx.recursionLimit} reached`);
    }
    if (json == null || Array.isArray(json) || typeof json != "object") {
      throw new Error(`cannot decode ${descString} from JSON: ${formatVal(json)}`);
    }
    const oneofSeen = /* @__PURE__ */ new Map();
    const fieldSeen = /* @__PURE__ */ new Set();
    const jsonKeys = Object.keys(json);
    for (let i = 0; i < jsonKeys.length; i++) {
      const jsonKey = jsonKeys[i];
      const jsonValue = json[jsonKey];
      const entry = fieldsByJsonKey.get(jsonKey);
      if (entry !== void 0) {
        const field3 = entry.field;
        if (fieldSeen.has(field3)) {
          throw new FieldError(field3, "set multiple times");
        }
        fieldSeen.add(field3);
        if (entry.oneofScalarNullSkip && jsonValue === null) {
          continue;
        }
        if (entry.oneof) {
          const seen2 = oneofSeen.get(entry.oneof);
          if (seen2 !== void 0) {
            throw new FieldError(entry.oneof, `oneof set multiple times by ${seen2.name} and ${field3.name}`);
          }
          oneofSeen.set(entry.oneof, field3);
        }
        entry.read(message, jsonValue, ctx);
      } else {
        const extension = jsonKey.startsWith("[") && jsonKey.endsWith("]") ? (_a = ctx.registry) === null || _a === void 0 ? void 0 : _a.getExtension(jsonKey.substring(1, jsonKey.length - 1)) : void 0;
        if ((extension === null || extension === void 0 ? void 0 : extension.extendee.typeName) == typeName) {
          const [container, field3, get] = createExtensionContainer(extension);
          compileFieldReader2(field3)(container[unsafeLocal], jsonValue, ctx);
          setExtension(message, extension, get());
        }
        if (extension === void 0 && !ctx.ignoreUnknownFields) {
          throw new Error(`cannot decode ${descString} from JSON: key "${jsonKey}" is unknown`);
        }
      }
    }
    ctx.depth--;
  };
  compiledReaders2.set(desc, compiled);
  for (const field3 of desc.fields) {
    const entry = {
      read: compileFieldReader2(field3),
      field: field3,
      oneof: field3.oneof,
      oneofScalarNullSkip: field3.oneof !== void 0 && field3.fieldKind == "scalar"
    };
    fieldsByJsonKey.set(field3.name, entry).set(field3.jsonName, entry);
  }
  return compiled;
}
function compileWkt2(desc) {
  if (!desc.typeName.startsWith("google.protobuf.")) {
    return void 0;
  }
  switch (desc.typeName) {
    case "google.protobuf.Any":
      return (message, json, ctx) => anyFromJson(message, json, ctx);
    case "google.protobuf.Timestamp":
      return (message, json) => timestampFromJson(message, json);
    case "google.protobuf.Duration":
      return (message, json) => durationFromJson(message, json);
    case "google.protobuf.FieldMask":
      return (message, json) => fieldMaskFromJson(message, json);
    case "google.protobuf.Struct":
      return (message, json, ctx) => structFromJson(message, json, ctx);
    case "google.protobuf.Value":
      return (message, json, ctx) => valueFromJson(message, json, ctx);
    case "google.protobuf.ListValue":
      return (message, json, ctx) => listValueFromJson(message, json, ctx);
    default:
      if (isWrapperDesc(desc)) {
        const valueField = desc.fields[0];
        const localName = valueField.localName;
        const scalar2 = valueField.scalar;
        const longAsString = valueField.longAsString;
        const readScalar = compileScalarConverter(valueField);
        return (message, json) => {
          if (json === null) {
            message[localName] = scalarZeroValue(scalar2, longAsString);
          } else {
            message[localName] = readScalar(json);
          }
        };
      }
      return void 0;
  }
}
function compileFieldReader2(field3) {
  switch (field3.fieldKind) {
    case "scalar":
      return compileScalarFieldReader2(field3);
    case "enum":
      return compileEnumFieldReader2(field3);
    case "message":
      return compileMessageFieldReader2(field3);
    case "list":
      return compileListFieldReader2(field3);
    case "map":
      return compileMapFieldReader2(field3);
  }
}
function compileScalarFieldReader2(field3) {
  const readScalar = compileScalarConverter(field3);
  const localName = field3.localName;
  if (field3.oneof) {
    const oneofLocalName = field3.oneof.localName;
    return (message, json) => {
      message[oneofLocalName] = {
        case: localName,
        value: readScalar(json)
      };
    };
  }
  const clear = compileClear(field3);
  return (message, json) => {
    if (json === null) {
      clear(message);
    } else {
      message[localName] = readScalar(json);
    }
  };
}
function compileClear(field3) {
  const localName = field3.localName;
  if (field3.presence != IMPLICIT6) {
    return (message) => {
      delete message[localName];
    };
  }
  if (field3.fieldKind == "enum") {
    const zero = field3.enum.values[0].number;
    return (message) => {
      message[localName] = zero;
    };
  }
  const scalar2 = field3.scalar;
  const longAsString = field3.longAsString;
  return (message) => {
    message[localName] = scalarZeroValue(scalar2, longAsString);
  };
}
function compileEnumFieldReader2(field3) {
  const readEnumValue = compileEnumConverter(field3.enum);
  const checkEnum = compileEnumCheck(field3.enum);
  const localName = field3.localName;
  const nullResets = field3.enum.typeName != "google.protobuf.NullValue";
  if (field3.oneof) {
    const oneofLocalName = field3.oneof.localName;
    return (message, json, ctx) => {
      if (json === null && nullResets) {
        const oneof = message[oneofLocalName];
        if (oneof.case === localName) {
          message[oneofLocalName] = { case: void 0 };
        }
        return;
      }
      const value = readEnumValue(json, ctx.ignoreUnknownFields);
      if (value === tokenIgnoredUnknownEnum) {
        return;
      }
      const check2 = checkEnum(value);
      if (check2 !== true) {
        throw new FieldError(field3, reasonSingular(field3, value, check2));
      }
      message[oneofLocalName] = { case: localName, value };
    };
  }
  const clear = compileClear(field3);
  return (message, json, ctx) => {
    if (json === null && nullResets) {
      clear(message);
      return;
    }
    const value = readEnumValue(json, ctx.ignoreUnknownFields);
    if (value === tokenIgnoredUnknownEnum) {
      return;
    }
    const check2 = checkEnum(value);
    if (check2 !== true) {
      throw new FieldError(field3, reasonSingular(field3, value, check2));
    }
    message[localName] = value;
  };
}
function compileMessageFieldReader2(field3) {
  const localName = field3.localName;
  const { toMessage, toLocal } = localMessageMapper(field3);
  const readChild = compiledReader2(field3.message);
  const nullResets = field3.message.typeName != "google.protobuf.Value";
  if (field3.oneof) {
    const oneofLocalName = field3.oneof.localName;
    return (message, json, ctx) => {
      const oneof = message[oneofLocalName];
      if (json === null && nullResets) {
        if (oneof.case === localName) {
          message[oneofLocalName] = { case: void 0 };
        }
        return;
      }
      const child = toMessage(oneof.case === localName ? oneof.value : void 0);
      readChild(child, json, ctx);
      message[oneofLocalName] = { case: localName, value: toLocal(child) };
    };
  }
  return (message, json, ctx) => {
    if (json === null && nullResets) {
      delete message[localName];
      return;
    }
    const child = toMessage(message[localName]);
    readChild(child, json, ctx);
    message[localName] = toLocal(child);
  };
}
function compileListFieldReader2(field3) {
  const localName = field3.localName;
  const readItem = compileListItemReader(field3);
  return (message, json, ctx) => {
    if (json === null) {
      return;
    }
    if (!Array.isArray(json)) {
      throw new FieldError(field3, "expected Array, got " + formatVal(json));
    }
    const items = message[localName];
    for (let i = 0; i < json.length; i++) {
      const value = readItem(json[i], ctx, items.length);
      if (value !== tokenIgnoredUnknownEnum) {
        items.push(value);
      }
    }
  };
}
function compileListItemReader(field3) {
  switch (field3.listKind) {
    case "scalar": {
      const parseScalar = compileScalarParse(field3);
      const checkValue = checkScalarValue(field3.scalar);
      const toLocal = compileScalarToLocal(field3);
      return (json, ctx, index) => {
        if (json === null) {
          throw new FieldError(field3, "list item must not be null");
        }
        const value = parseScalar(json);
        const check2 = checkValue(value);
        if (check2 !== true) {
          throw new FieldError(field3, `list item #${index + 1}: ${reasonSingular(field3, value, check2)}`);
        }
        return toLocal(value);
      };
    }
    case "enum": {
      const readEnumValue = compileEnumConverter(field3.enum);
      const checkEnum = compileEnumCheck(field3.enum);
      const nullResets = field3.enum.typeName != "google.protobuf.NullValue";
      return (json, ctx, index) => {
        if (json === null && nullResets) {
          throw new FieldError(field3, "list item must not be null");
        }
        const value = readEnumValue(json, ctx.ignoreUnknownFields);
        if (value === tokenIgnoredUnknownEnum) {
          return value;
        }
        const check2 = checkEnum(value);
        if (check2 !== true) {
          throw new FieldError(field3, `list item #${index + 1}: ${reasonSingular(field3, value, check2)}`);
        }
        return value;
      };
    }
    case "message": {
      const { toMessage, toLocal } = localMessageMapper(field3);
      const readChild = compiledReader2(field3.message);
      const nullResets = field3.message.typeName != "google.protobuf.Value";
      return (json, ctx) => {
        if (json === null && nullResets) {
          throw new FieldError(field3, "list item must not be null");
        }
        const child = toMessage(void 0);
        readChild(child, json, ctx);
        return toLocal(child);
      };
    }
  }
}
function compileMapFieldReader2(field3) {
  const localName = field3.localName;
  const mapKey = field3.mapKey;
  const parseMapKey = compileMapKeyParse(mapKey);
  const checkMapKey = checkScalarValue(mapKey);
  let parseValue;
  let checkValue;
  let toLocalValue = (value) => value;
  let nullResets = true;
  switch (field3.mapKind) {
    case "scalar": {
      parseValue = compileScalarParse(field3);
      checkValue = checkScalarValue(field3.scalar);
      toLocalValue = compileScalarToLocal(field3);
      break;
    }
    case "enum": {
      const readEnumValue = compileEnumConverter(field3.enum);
      parseValue = (json, ctx) => readEnumValue(json, ctx.ignoreUnknownFields);
      checkValue = compileEnumCheck(field3.enum);
      nullResets = field3.enum.typeName != "google.protobuf.NullValue";
      break;
    }
    case "message": {
      const { toMessage, toLocal } = localMessageMapper(field3);
      const readChild = compiledReader2(field3.message);
      nullResets = field3.message.typeName != "google.protobuf.Value";
      parseValue = (json, ctx) => {
        const child = toMessage(void 0);
        readChild(child, json, ctx);
        return toLocal(child);
      };
      break;
    }
  }
  return (message, json, ctx) => {
    if (json === null) {
      return;
    }
    if (typeof json != "object" || Array.isArray(json)) {
      throw new FieldError(field3, "expected object, got " + formatVal(json));
    }
    const record = message[localName];
    const seen2 = /* @__PURE__ */ new Set();
    const jsonMapKeys = Object.keys(json);
    for (let i = 0; i < jsonMapKeys.length; i++) {
      const jsonMapKey = jsonMapKeys[i];
      const jsonMapValue = json[jsonMapKey];
      const key4 = parseMapKey(jsonMapKey);
      if (seen2.has(key4)) {
        throw new FieldError(field3, `duplicate map key "${jsonMapKey}"`);
      }
      seen2.add(key4);
      if (jsonMapValue === null && nullResets) {
        throw new FieldError(field3, "map value must not be null");
      }
      const value = parseValue(jsonMapValue, ctx);
      if (value === tokenIgnoredUnknownEnum) {
        continue;
      }
      const checkKey = checkMapKey(key4);
      if (checkKey !== true) {
        throw new FieldError(field3, `invalid map key: ${reasonSingular({ scalar: mapKey }, key4, checkKey)}`);
      }
      if (checkValue !== void 0) {
        const check2 = checkValue(value);
        if (check2 !== true) {
          throw new FieldError(field3, `map entry ${formatVal(key4)}: ${reasonSingular(field3, value, check2)}`);
        }
      }
      setOwn(record, key4, toLocalValue(value));
    }
  };
}
function compileEnumConverter(desc) {
  const zero = desc.values[0].number;
  const numbers = /* @__PURE__ */ new Map();
  for (const value of desc.values) {
    numbers.set(value.jsonName, value.number);
  }
  for (const value of desc.values) {
    numbers.set(value.name, value.number);
  }
  return (json, ignoreUnknownFields) => {
    if (json === null) {
      return zero;
    }
    switch (typeof json) {
      case "number":
        if (Number.isInteger(json)) {
          return json;
        }
        break;
      case "string": {
        const number = numbers.get(json);
        if (number !== void 0) {
          return number;
        }
        if (ignoreUnknownFields) {
          return tokenIgnoredUnknownEnum;
        }
        break;
      }
    }
    throw new Error(`cannot decode ${desc} from JSON: ${formatVal(json)}`);
  };
}
function compileEnumCheck(desc) {
  if (desc.open) {
    return checkScalarValue(ScalarType.INT32);
  }
  const values = desc.values;
  return (value) => values.some((v) => v.number === value);
}
function compileScalarConverter(field3) {
  const parseScalar = compileScalarParse(field3);
  const checkValue = checkScalarValue(field3.scalar);
  const toLocal = compileScalarToLocal(field3);
  return (json) => {
    const value = parseScalar(json);
    const check2 = checkValue(value);
    if (check2 !== true) {
      throw new FieldError(field3, reasonSingular(field3, value, check2));
    }
    return toLocal(value);
  };
}
function compileScalarParse(field3) {
  switch (field3.scalar) {
    // float, double: JSON value will be a number or one of the special string values "NaN", "Infinity", and "-Infinity".
    // Either numbers or strings are accepted. Exponent notation is also accepted.
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      return (json) => {
        if (json === "NaN")
          return NaN;
        if (json === "Infinity")
          return Number.POSITIVE_INFINITY;
        if (json === "-Infinity")
          return Number.NEGATIVE_INFINITY;
        if (typeof json == "number") {
          if (Number.isNaN(json)) {
            throw new FieldError(field3, "unexpected NaN number");
          }
          if (!Number.isFinite(json)) {
            throw new FieldError(field3, "unexpected infinite number");
          }
          return json;
        }
        if (typeof json == "string") {
          if (json === "") {
            return json;
          }
          if (json.trim().length !== json.length) {
            return json;
          }
          const float = Number(json);
          if (!Number.isFinite(float)) {
            return json;
          }
          return float;
        }
        return json;
      };
    // int32, fixed32, uint32: JSON value will be a decimal number. Either numbers or strings are accepted.
    case ScalarType.INT32:
    case ScalarType.FIXED32:
    case ScalarType.SFIXED32:
    case ScalarType.SINT32:
    case ScalarType.UINT32:
      return int32FromJson;
    // bytes: JSON value will be the data encoded as a string using standard base64 encoding with paddings.
    // Either standard or URL-safe base64 encoding with/without paddings are accepted.
    case ScalarType.BYTES:
      return (json) => {
        if (typeof json == "string") {
          if (json === "") {
            return new Uint8Array(0);
          }
          try {
            return base64Decode(json);
          } catch (e) {
            const message = e instanceof Error ? e.message : String(e);
            throw new FieldError(field3, message);
          }
        }
        return json;
      };
    // int64, sfixed64, sint64, fixed64, uint64: The validation step accepts
    // string and number. string, bool: no conversion.
    default:
      return (json) => json;
  }
}
function compileScalarToLocal(field3) {
  const longAsString = field3.fieldKind !== "map" && field3.longAsString;
  switch (field3.scalar) {
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      if (longAsString) {
        return (value) => String(value);
      }
      return (value) => typeof value == "string" || typeof value == "number" ? protoInt64.parse(value) : value;
    case ScalarType.FIXED64:
    case ScalarType.UINT64:
      if (longAsString) {
        return (value) => String(value);
      }
      return (value) => typeof value == "string" || typeof value == "number" ? protoInt64.uParse(value) : value;
    default:
      return (value) => value;
  }
}
function compileMapKeyParse(type) {
  switch (type) {
    case ScalarType.BOOL:
      return (jsonString) => {
        switch (jsonString) {
          case "true":
            return true;
          case "false":
            return false;
        }
        return jsonString;
      };
    case ScalarType.INT32:
    case ScalarType.FIXED32:
    case ScalarType.UINT32:
    case ScalarType.SFIXED32:
    case ScalarType.SINT32:
      return int32FromJson;
    case ScalarType.INT64:
    case ScalarType.SINT64:
    case ScalarType.SFIXED64:
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
      return (jsonString) => /^-?0+$/.test(jsonString) ? "0" : jsonString.replace(/^(-?)0+(?=\d)/, "$1");
    default:
      return (jsonString) => jsonString;
  }
}
function int32FromJson(json) {
  if (typeof json == "string") {
    if (json === "") {
      return json;
    }
    if (json.trim().length !== json.length) {
      return json;
    }
    const num = Number(json);
    if (Number.isNaN(num)) {
      return json;
    }
    return num;
  }
  return json;
}
function parseJsonString(jsonString, typeName) {
  let json;
  try {
    json = JSON.parse(jsonString);
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    throw new Error(
      `cannot decode message ${typeName} from JSON: ${message}`,
      // @ts-expect-error we use the ES2022 error CTOR option "cause" for better stack traces
      { cause: e }
    );
  }
  checkDuplicateKeys(jsonString, typeName);
  return json;
}
function checkDuplicateKeys(jsonString, typeName) {
  const stack = [];
  let expectKey = false;
  let i = 0;
  while (i < jsonString.length) {
    switch (jsonString[i]) {
      case "{":
        stack.push(/* @__PURE__ */ new Set());
        expectKey = true;
        i++;
        break;
      case "[":
        stack.push(null);
        expectKey = false;
        i++;
        break;
      case "}":
      case "]":
        stack.pop();
        expectKey = false;
        i++;
        break;
      case ",":
        expectKey = stack[stack.length - 1] != null;
        i++;
        break;
      case ":":
        expectKey = false;
        i++;
        break;
      case '"': {
        const open3 = i++;
        let escaped2 = false;
        while (i < jsonString.length) {
          if (jsonString[i] == "\\") {
            escaped2 = true;
            i += 2;
            continue;
          }
          if (jsonString[i] == '"') {
            break;
          }
          i++;
        }
        const close = i++;
        const seen2 = stack[stack.length - 1];
        if (expectKey && seen2) {
          const name = escaped2 ? JSON.parse(jsonString.substring(open3, close + 1)) : jsonString.substring(open3 + 1, close);
          if (seen2.has(name)) {
            throw new Error(`cannot decode message ${typeName} from JSON: duplicate object key "${name}"`);
          }
          seen2.add(name);
        }
        expectKey = false;
        break;
      }
      default:
        i++;
        break;
    }
  }
}
function anyFromJson(any, json, ctx) {
  var _a;
  if (json === null || Array.isArray(json) || typeof json != "object") {
    throw new Error(`cannot decode message ${any.$typeName} from JSON: expected object but got ${formatVal(json)}`);
  }
  if (Object.keys(json).length == 0) {
    return;
  }
  const typeUrl = json["@type"];
  if (typeof typeUrl != "string" || typeUrl == "") {
    throw new Error(`cannot decode message ${any.$typeName} from JSON: "@type" is empty`);
  }
  const typeName = typeUrl.includes("/") ? typeUrl.substring(typeUrl.lastIndexOf("/") + 1) : typeUrl;
  if (!typeName.length) {
    throw new Error(`cannot decode message ${any.$typeName} from JSON: "@type" is invalid`);
  }
  const desc = (_a = ctx.registry) === null || _a === void 0 ? void 0 : _a.getMessage(typeName);
  if (!desc) {
    throw new Error(`cannot decode message ${any.$typeName} from JSON: ${typeUrl} is not in the type registry`);
  }
  const message = create(desc);
  if (hasCustomJsonRepresentation(desc) && Object.prototype.hasOwnProperty.call(json, "value")) {
    compiledReader2(desc)(message, json.value, ctx);
  } else {
    const copy2 = {};
    for (const key4 of Object.keys(json)) {
      if (key4 !== "@type") {
        setOwn(copy2, key4, json[key4]);
      }
    }
    compiledReader2(desc)(message, copy2, ctx);
  }
  anyPack(desc, message, any);
}
function timestampFromJson(timestamp, json) {
  if (typeof json !== "string") {
    throw new Error(`cannot decode message ${timestamp.$typeName} from JSON: ${formatVal(json)}`);
  }
  const matches2 = json.match(/^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,9}))?(?:Z|([+-][0-9][0-9]:[0-9][0-9]))$/);
  if (!matches2) {
    throw new Error(`cannot decode message ${timestamp.$typeName} from JSON: invalid RFC 3339 string`);
  }
  const ms = Date.parse(
    // biome-ignore format: want this to read well
    matches2[1] + "-" + matches2[2] + "-" + matches2[3] + "T" + matches2[4] + ":" + matches2[5] + ":" + matches2[6] + (matches2[8] ? matches2[8] : "Z")
  );
  if (Number.isNaN(ms)) {
    throw new Error(`cannot decode message ${timestamp.$typeName} from JSON: invalid RFC 3339 string`);
  }
  if (ms < timestampMsMin || ms > timestampMsMax) {
    throw new Error(`cannot decode message ${timestamp.$typeName} from JSON: must be from 0001-01-01T00:00:00Z to 9999-12-31T23:59:59Z inclusive`);
  }
  timestamp.seconds = protoInt64.parse(ms / 1e3);
  timestamp.nanos = 0;
  if (matches2[7]) {
    timestamp.nanos = parseInt("1" + matches2[7] + "0".repeat(9 - matches2[7].length)) - 1e9;
  }
}
function durationFromJson(duration, json) {
  if (typeof json !== "string") {
    throw new Error(`cannot decode message ${duration.$typeName} from JSON: ${formatVal(json)}`);
  }
  const match = json.match(/^(-?[0-9]+)(?:\.([0-9]+))?s/);
  if (match === null) {
    throw new Error(`cannot decode message ${duration.$typeName} from JSON: ${formatVal(json)}`);
  }
  const longSeconds = Number(match[1]);
  if (longSeconds > durationSecondsMax || longSeconds < durationSecondsMin) {
    throw new Error(`cannot decode message ${duration.$typeName} from JSON: ${formatVal(json)}`);
  }
  duration.seconds = protoInt64.parse(longSeconds);
  if (typeof match[2] !== "string") {
    return;
  }
  const nanosStr = match[2] + "0".repeat(9 - match[2].length);
  duration.nanos = parseInt(nanosStr);
  if (longSeconds < 0 || Object.is(longSeconds, -0)) {
    duration.nanos = -duration.nanos;
  }
}
function fieldMaskFromJson(fieldMask, json) {
  if (typeof json !== "string") {
    throw new Error(`cannot decode message ${fieldMask.$typeName} from JSON: ${formatVal(json)}`);
  }
  if (json === "") {
    return;
  }
  fieldMask.paths = json.split(",").map((path3) => {
    if (path3.includes("_")) {
      throw new Error(`cannot decode message ${fieldMask.$typeName} from JSON: path names must be lowerCamelCase`);
    }
    return protoSnakeCase(path3);
  });
}
function structFromJson(struct, json, ctx) {
  if (typeof json != "object" || json == null || Array.isArray(json)) {
    throw new Error(`cannot decode message ${struct.$typeName} from JSON ${formatVal(json)}`);
  }
  const keys = Object.keys(json);
  for (let i = 0; i < keys.length; i++) {
    const key4 = keys[i];
    const parsedValue = create(ValueSchema);
    valueFromJson(parsedValue, json[key4], ctx);
    setOwn(struct.fields, key4, parsedValue);
  }
}
function valueFromJson(value, json, ctx) {
  if (++ctx.depth > ctx.recursionLimit) {
    throw new Error(`cannot decode ${value.$typeName} from JSON: maximum recursion depth of ${ctx.recursionLimit} reached`);
  }
  switch (typeof json) {
    case "number":
      value.kind = { case: "numberValue", value: json };
      break;
    case "string":
      value.kind = { case: "stringValue", value: json };
      break;
    case "boolean":
      value.kind = { case: "boolValue", value: json };
      break;
    case "object":
      if (json === null) {
        value.kind = { case: "nullValue", value: NullValue.NULL_VALUE };
      } else if (Array.isArray(json)) {
        const listValue = create(ListValueSchema);
        listValueFromJson(listValue, json, ctx);
        value.kind = { case: "listValue", value: listValue };
      } else {
        const struct = create(StructSchema);
        structFromJson(struct, json, ctx);
        value.kind = { case: "structValue", value: struct };
      }
      break;
    default:
      throw new Error(`cannot decode message ${value.$typeName} from JSON ${formatVal(json)}`);
  }
  ctx.depth--;
  return value;
}
function listValueFromJson(listValue, json, ctx) {
  if (!Array.isArray(json)) {
    throw new Error(`cannot decode message ${listValue.$typeName} from JSON ${formatVal(json)}`);
  }
  for (let i = 0; i < json.length; i++) {
    const value = create(ValueSchema);
    valueFromJson(value, json[i], ctx);
    listValue.values.push(value);
  }
}
var IMPLICIT6, compiledReaders2, tokenIgnoredUnknownEnum;
var init_from_json = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/from-json.js"() {
    init_descriptors();
    init_proto_int64();
    init_create();
    init_error();
    init_reflect_check();
    init_names();
    init_scalar();
    init_unsafe();
    init_message();
    init_base64_encoding();
    init_wkt();
    init_extensions();
    init_json();
    IMPLICIT6 = 2;
    compiledReaders2 = /* @__PURE__ */ new WeakMap();
    tokenIgnoredUnknownEnum = /* @__PURE__ */ Symbol();
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/merge.js
var init_merge = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/merge.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/unknown-enum.js
var init_unknown_enum = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/unknown-enum.js"() {
  }
});

// demo/web/node_modules/@bufbuild/protobuf/dist/esm/index.js
var init_esm = __esm({
  "demo/web/node_modules/@bufbuild/protobuf/dist/esm/index.js"() {
    init_types2();
    init_is_message();
    init_create();
    init_clone();
    init_descriptors();
    init_equals();
    init_fields();
    init_registry();
    init_to_binary();
    init_from_binary();
    init_to_json();
    init_from_json();
    init_merge();
    init_proto_int64();
    init_unknown_enum();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/code-string.js
function codeToString(value) {
  const name = Code[value];
  if (typeof name != "string") {
    return value.toString();
  }
  return name[0].toLowerCase() + name.substring(1).replace(/[A-Z]/g, (c) => "_" + c.toLowerCase());
}
function codeFromString(value) {
  if (!stringToCode) {
    stringToCode = {};
    for (const value2 of Object.values(Code)) {
      if (typeof value2 == "string") {
        continue;
      }
      stringToCode[codeToString(value2)] = value2;
    }
  }
  return stringToCode[value];
}
var stringToCode;
var init_code_string = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/code-string.js"() {
    init_code();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/connect-error.js
function createMessage(message, code) {
  return message.length ? `[${codeToString(code)}] ${message}` : `[${codeToString(code)}]`;
}
var ConnectError;
var init_connect_error = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/connect-error.js"() {
    init_code();
    init_esm();
    init_code_string();
    ConnectError = class _ConnectError extends Error {
      /**
       * Create a new ConnectError.
       * If no code is provided, code "unknown" is used.
       * Outgoing details are only relevant for the server side - a service may
       * raise an error with details, and it is up to the protocol implementation
       * to encode and send the details along with the error.
       */
      constructor(message, code = Code.Unknown, metadata, outgoingDetails, cause) {
        super(createMessage(message, code));
        this.name = "ConnectError";
        this.isWireError = false;
        Object.setPrototypeOf(this, new.target.prototype);
        this.rawMessage = message;
        this.code = code;
        this.metadata = new Headers(metadata !== null && metadata !== void 0 ? metadata : {});
        this.details = outgoingDetails !== null && outgoingDetails !== void 0 ? outgoingDetails : [];
        this.cause = cause;
      }
      /**
       * Convert any value - typically a caught error into a ConnectError,
       * following these rules:
       * - If the value is already a ConnectError, return it as is.
       * - If the value is an AbortError or TimeoutError from the fetch API, return
       *   the message of the error with code Canceled.
       * - For other Errors, return the error message with code Unknown by default.
       * - For other values, return the values String representation as a message,
       *   with the code Unknown by default.
       * The original value will be used for the "cause" property for the new
       * ConnectError.
       */
      static from(reason, code = Code.Unknown) {
        if (reason instanceof _ConnectError) {
          return reason;
        }
        if (reason instanceof Error) {
          if (reason.name == "AbortError" || reason.name == "TimeoutError") {
            return new _ConnectError(reason.message, Code.Canceled);
          }
          return new _ConnectError(reason.message, code, void 0, void 0, reason);
        }
        return new _ConnectError(String(reason), code, void 0, void 0, reason);
      }
      static [Symbol.hasInstance](v) {
        if (!(v instanceof Error)) {
          return false;
        }
        if (Object.getPrototypeOf(v) === _ConnectError.prototype) {
          return true;
        }
        return v.name === "ConnectError" && "code" in v && typeof v.code === "number" && "metadata" in v && "details" in v && Array.isArray(v.details) && "rawMessage" in v && typeof v.rawMessage == "string" && "cause" in v;
      }
      findDetails(typeOrRegistry) {
        const registry = typeOrRegistry.kind === "message" ? {
          getMessage: (typeName) => typeName === typeOrRegistry.typeName ? typeOrRegistry : void 0
        } : typeOrRegistry;
        const details = [];
        for (const data of this.details) {
          if ("desc" in data) {
            if (registry.getMessage(data.desc.typeName)) {
              details.push(create(data.desc, data.value));
            }
            continue;
          }
          const desc = registry.getMessage(data.type);
          if (desc) {
            try {
              details.push(fromBinary(desc, data.value));
            } catch (_) {
            }
          }
        }
        return details;
      }
    };
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/http-headers.js
function appendHeaders(...headers) {
  const h = new Headers();
  for (const e of headers) {
    e.forEach((value, key4) => {
      h.append(key4, value);
    });
  }
  return h;
}
var init_http_headers = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/http-headers.js"() {
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/any-client.js
function makeAnyClient(service, createMethod) {
  const client2 = {};
  for (const desc of service.methods) {
    const method = createMethod(desc);
    if (method != null) {
      client2[desc.localName] = method;
    }
  }
  return client2;
}
var init_any_client = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/any-client.js"() {
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/compression.js
var compressedFlag;
var init_compression = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/compression.js"() {
    compressedFlag = 1;
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/limit-io.js
function assertReadMaxBytes(readMaxBytes, bytesRead, totalSizeKnown = false) {
  if (bytesRead > readMaxBytes) {
    let message = `message size is larger than configured readMaxBytes ${readMaxBytes}`;
    if (totalSizeKnown) {
      message = `message size ${bytesRead} is larger than configured readMaxBytes ${readMaxBytes}`;
    }
    throw new ConnectError(message, Code.ResourceExhausted);
  }
}
var init_limit_io = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/limit-io.js"() {
    init_connect_error();
    init_code();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/envelope.js
function createEnvelopeDecoder(readMaxBytes) {
  return new EnvelopeDecoderImpl(readMaxBytes);
}
function createEnvelopeReadableStream(stream) {
  let reader;
  const buffer = createEnvelopeDecoder(4294967295);
  return new ReadableStream({
    start() {
      reader = stream.getReader();
    },
    async pull(controller) {
      let enqueuedOnce = false;
      while (!enqueuedOnce) {
        const result2 = await reader.read();
        if (result2.done) {
          if (buffer.byteLength > 0) {
            controller.error(new ConnectError("protocol error: incomplete envelope", Code.InvalidArgument));
          }
          controller.close();
        } else {
          for (const env of buffer.decode(result2.value)) {
            controller.enqueue(env);
            enqueuedOnce = true;
          }
        }
      }
    }
  });
}
function encodeEnvelope(flags, data) {
  const bytes4 = new Uint8Array(data.length + 5);
  bytes4.set(data, 5);
  const v = new DataView(bytes4.buffer, bytes4.byteOffset, bytes4.byteLength);
  v.setUint8(0, flags);
  v.setUint32(1, data.length);
  return bytes4;
}
var EnvelopeDecoderImpl;
var init_envelope = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/envelope.js"() {
    init_connect_error();
    init_code();
    init_limit_io();
    EnvelopeDecoderImpl = class {
      constructor(readMaxBytes) {
        this.readMaxBytes = readMaxBytes;
        this.header = new Uint8Array(5);
        this.headerView = new DataView(this.header.buffer);
        this.buf = [];
      }
      get byteLength() {
        return this.buf.reduce((a, b) => a + b.byteLength, 0);
      }
      decode(chunk) {
        this.buf.push(chunk);
        const envs = [];
        for (; ; ) {
          let env = this.pop();
          if (!env) {
            break;
          }
          envs.push(env);
        }
        return envs;
      }
      // consume an enveloped message
      pop() {
        if (!this.env) {
          this.env = this.head();
          if (!this.env) {
            return void 0;
          }
        }
        if (this.cons(this.env.data)) {
          const env = this.env;
          this.env = void 0;
          return env;
        }
        return void 0;
      }
      // consume header
      head() {
        if (!this.cons(this.header)) {
          return void 0;
        }
        const flags = this.headerView.getUint8(0);
        const length = this.headerView.getUint32(1);
        assertReadMaxBytes(this.readMaxBytes, length, true);
        return {
          flags,
          data: new Uint8Array(length)
        };
      }
      // consume from buffer, fill target
      cons(target) {
        const wantLength = target.byteLength;
        if (this.byteLength < wantLength) {
          return false;
        }
        let offset = 0;
        while (offset < wantLength) {
          const chunk = this.buf.shift();
          if (chunk.byteLength > wantLength - offset) {
            target.set(chunk.subarray(0, wantLength - offset), offset);
            this.buf.unshift(chunk.subarray(wantLength - offset));
            offset += wantLength - offset;
          } else {
            target.set(chunk, offset);
            offset += chunk.byteLength;
          }
        }
        return true;
      }
    };
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/async-iterable.js
function createAsyncIterable(items) {
  return __asyncGenerator(this, arguments, function* createAsyncIterable_1() {
    yield __await(yield* __asyncDelegator(__asyncValues(items)));
  });
}
var __asyncValues, __await, __asyncGenerator, __asyncDelegator;
var init_async_iterable = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/async-iterable.js"() {
    __asyncValues = function(o) {
      if (!Symbol.asyncIterator) throw new TypeError("Symbol.asyncIterator is not defined.");
      var m = o[Symbol.asyncIterator], i;
      return m ? m.call(o) : (o = typeof __values === "function" ? __values(o) : o[Symbol.iterator](), i = {}, verb("next"), verb("throw"), verb("return"), i[Symbol.asyncIterator] = function() {
        return this;
      }, i);
      function verb(n2) {
        i[n2] = o[n2] && function(v) {
          return new Promise(function(resolve, reject) {
            v = o[n2](v), settle2(resolve, reject, v.done, v.value);
          });
        };
      }
      function settle2(resolve, reject, d, v) {
        Promise.resolve(v).then(function(v2) {
          resolve({ value: v2, done: d });
        }, reject);
      }
    };
    __await = function(v) {
      return this instanceof __await ? (this.v = v, this) : new __await(v);
    };
    __asyncGenerator = function(thisArg, _arguments, generator) {
      if (!Symbol.asyncIterator) throw new TypeError("Symbol.asyncIterator is not defined.");
      var g = generator.apply(thisArg, _arguments || []), i, q2 = [];
      return i = Object.create((typeof AsyncIterator === "function" ? AsyncIterator : Object).prototype), verb("next"), verb("throw"), verb("return", awaitReturn), i[Symbol.asyncIterator] = function() {
        return this;
      }, i;
      function awaitReturn(f) {
        return function(v) {
          return Promise.resolve(v).then(f, reject);
        };
      }
      function verb(n2, f) {
        if (g[n2]) {
          i[n2] = function(v) {
            return new Promise(function(a, b) {
              q2.push([n2, v, a, b]) > 1 || resume(n2, v);
            });
          };
          if (f) i[n2] = f(i[n2]);
        }
      }
      function resume(n2, v) {
        try {
          step(g[n2](v));
        } catch (e) {
          settle2(q2[0][3], e);
        }
      }
      function step(r) {
        r.value instanceof __await ? Promise.resolve(r.value.v).then(fulfill, reject) : settle2(q2[0][2], r);
      }
      function fulfill(value) {
        resume("next", value);
      }
      function reject(value) {
        resume("throw", value);
      }
      function settle2(f, v) {
        if (f(v), q2.shift(), q2.length) resume(q2[0][0], q2[0][1]);
      }
    };
    __asyncDelegator = function(o) {
      var i, p;
      return i = {}, verb("next"), verb("throw", function(e) {
        throw e;
      }), verb("return"), i[Symbol.iterator] = function() {
        return this;
      }, i;
      function verb(n2, f) {
        i[n2] = o[n2] ? function(v) {
          return (p = !p) ? { value: __await(o[n2](v)), done: false } : f ? f(v) : v;
        } : f;
      }
    };
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/promise-client.js
function createClient(service, transport2) {
  return makeAnyClient(service, (method) => {
    switch (method.methodKind) {
      case "unary":
        return createUnaryFn(transport2, method);
      case "server_streaming":
        return createServerStreamingFn(transport2, method);
      case "client_streaming":
        return createClientStreamingFn(transport2, method);
      case "bidi_streaming":
        return createBiDiStreamingFn(transport2, method);
      default:
        return null;
    }
  });
}
function createUnaryFn(transport2, method) {
  return async (input2, options2) => {
    var _a, _b;
    const response = await transport2.unary(method, options2 === null || options2 === void 0 ? void 0 : options2.signal, options2 === null || options2 === void 0 ? void 0 : options2.timeoutMs, options2 === null || options2 === void 0 ? void 0 : options2.headers, input2, options2 === null || options2 === void 0 ? void 0 : options2.contextValues);
    (_a = options2 === null || options2 === void 0 ? void 0 : options2.onHeader) === null || _a === void 0 ? void 0 : _a.call(options2, response.header);
    (_b = options2 === null || options2 === void 0 ? void 0 : options2.onTrailer) === null || _b === void 0 ? void 0 : _b.call(options2, response.trailer);
    return response.message;
  };
}
function createServerStreamingFn(transport2, method) {
  return (input2, options2) => handleStreamResponse(transport2.stream(method, options2 === null || options2 === void 0 ? void 0 : options2.signal, options2 === null || options2 === void 0 ? void 0 : options2.timeoutMs, options2 === null || options2 === void 0 ? void 0 : options2.headers, createAsyncIterable([input2]), options2 === null || options2 === void 0 ? void 0 : options2.contextValues), options2);
}
function createClientStreamingFn(transport2, method) {
  return async (request, options2) => {
    var _a, e_1, _b, _c;
    var _d, _e;
    const response = await transport2.stream(method, options2 === null || options2 === void 0 ? void 0 : options2.signal, options2 === null || options2 === void 0 ? void 0 : options2.timeoutMs, options2 === null || options2 === void 0 ? void 0 : options2.headers, request, options2 === null || options2 === void 0 ? void 0 : options2.contextValues);
    (_d = options2 === null || options2 === void 0 ? void 0 : options2.onHeader) === null || _d === void 0 ? void 0 : _d.call(options2, response.header);
    let singleMessage;
    let count4 = 0;
    try {
      for (var _f = true, _g = __asyncValues2(response.message), _h; _h = await _g.next(), _a = _h.done, !_a; _f = true) {
        _c = _h.value;
        _f = false;
        const message = _c;
        singleMessage = message;
        count4++;
      }
    } catch (e_1_1) {
      e_1 = { error: e_1_1 };
    } finally {
      try {
        if (!_f && !_a && (_b = _g.return)) await _b.call(_g);
      } finally {
        if (e_1) throw e_1.error;
      }
    }
    if (!singleMessage) {
      throw new ConnectError("protocol error: missing response message", Code.Unimplemented);
    }
    if (count4 > 1) {
      throw new ConnectError("protocol error: received extra messages for client streaming method", Code.Unimplemented);
    }
    (_e = options2 === null || options2 === void 0 ? void 0 : options2.onTrailer) === null || _e === void 0 ? void 0 : _e.call(options2, response.trailer);
    return singleMessage;
  };
}
function createBiDiStreamingFn(transport2, method) {
  return (request, options2) => handleStreamResponse(transport2.stream(method, options2 === null || options2 === void 0 ? void 0 : options2.signal, options2 === null || options2 === void 0 ? void 0 : options2.timeoutMs, options2 === null || options2 === void 0 ? void 0 : options2.headers, request, options2 === null || options2 === void 0 ? void 0 : options2.contextValues), options2);
}
function handleStreamResponse(stream, options2) {
  const it = (function() {
    return __asyncGenerator2(this, arguments, function* () {
      var _a, _b;
      const response = yield __await2(stream);
      (_a = options2 === null || options2 === void 0 ? void 0 : options2.onHeader) === null || _a === void 0 ? void 0 : _a.call(options2, response.header);
      yield __await2(yield* __asyncDelegator2(__asyncValues2(response.message)));
      (_b = options2 === null || options2 === void 0 ? void 0 : options2.onTrailer) === null || _b === void 0 ? void 0 : _b.call(options2, response.trailer);
    });
  })()[Symbol.asyncIterator]();
  return {
    [Symbol.asyncIterator]: () => ({
      next: () => it.next()
    })
  };
}
var __asyncValues2, __await2, __asyncDelegator2, __asyncGenerator2;
var init_promise_client = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/promise-client.js"() {
    init_any_client();
    init_connect_error();
    init_code();
    init_async_iterable();
    __asyncValues2 = function(o) {
      if (!Symbol.asyncIterator) throw new TypeError("Symbol.asyncIterator is not defined.");
      var m = o[Symbol.asyncIterator], i;
      return m ? m.call(o) : (o = typeof __values === "function" ? __values(o) : o[Symbol.iterator](), i = {}, verb("next"), verb("throw"), verb("return"), i[Symbol.asyncIterator] = function() {
        return this;
      }, i);
      function verb(n2) {
        i[n2] = o[n2] && function(v) {
          return new Promise(function(resolve, reject) {
            v = o[n2](v), settle2(resolve, reject, v.done, v.value);
          });
        };
      }
      function settle2(resolve, reject, d, v) {
        Promise.resolve(v).then(function(v2) {
          resolve({ value: v2, done: d });
        }, reject);
      }
    };
    __await2 = function(v) {
      return this instanceof __await2 ? (this.v = v, this) : new __await2(v);
    };
    __asyncDelegator2 = function(o) {
      var i, p;
      return i = {}, verb("next"), verb("throw", function(e) {
        throw e;
      }), verb("return"), i[Symbol.iterator] = function() {
        return this;
      }, i;
      function verb(n2, f) {
        i[n2] = o[n2] ? function(v) {
          return (p = !p) ? { value: __await2(o[n2](v)), done: false } : f ? f(v) : v;
        } : f;
      }
    };
    __asyncGenerator2 = function(thisArg, _arguments, generator) {
      if (!Symbol.asyncIterator) throw new TypeError("Symbol.asyncIterator is not defined.");
      var g = generator.apply(thisArg, _arguments || []), i, q2 = [];
      return i = Object.create((typeof AsyncIterator === "function" ? AsyncIterator : Object).prototype), verb("next"), verb("throw"), verb("return", awaitReturn), i[Symbol.asyncIterator] = function() {
        return this;
      }, i;
      function awaitReturn(f) {
        return function(v) {
          return Promise.resolve(v).then(f, reject);
        };
      }
      function verb(n2, f) {
        if (g[n2]) {
          i[n2] = function(v) {
            return new Promise(function(a, b) {
              q2.push([n2, v, a, b]) > 1 || resume(n2, v);
            });
          };
          if (f) i[n2] = f(i[n2]);
        }
      }
      function resume(n2, v) {
        try {
          step(g[n2](v));
        } catch (e) {
          settle2(q2[0][3], e);
        }
      }
      function step(r) {
        r.value instanceof __await2 ? Promise.resolve(r.value.v).then(fulfill, reject) : settle2(q2[0][2], r);
      }
      function fulfill(value) {
        resume("next", value);
      }
      function reject(value) {
        resume("throw", value);
      }
      function settle2(f, v) {
        if (f(v), q2.shift(), q2.length) resume(q2[0][0], q2[0][1]);
      }
    };
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/signals.js
function createLinkedAbortController(...signals) {
  const controller = new AbortController();
  const sa = signals.filter((s2) => s2 !== void 0).concat(controller.signal);
  for (const signal of sa) {
    if (signal.aborted) {
      onAbort.apply(signal);
      break;
    }
    signal.addEventListener("abort", onAbort);
  }
  function onAbort() {
    if (!controller.signal.aborted) {
      controller.abort(getAbortSignalReason(this));
    }
    for (const signal of sa) {
      signal.removeEventListener("abort", onAbort);
    }
  }
  return controller;
}
function createDeadlineSignal(timeoutMs) {
  const controller = new AbortController();
  const listener = () => {
    controller.abort(new ConnectError("the operation timed out", Code.DeadlineExceeded));
  };
  let timeoutId;
  if (timeoutMs !== void 0) {
    if (timeoutMs <= 0)
      listener();
    else
      timeoutId = setTimeout(listener, timeoutMs);
  }
  return {
    signal: controller.signal,
    cleanup: () => clearTimeout(timeoutId)
  };
}
function getAbortSignalReason(signal) {
  if (!signal.aborted) {
    return void 0;
  }
  if (signal.reason !== void 0) {
    return signal.reason;
  }
  const e = new Error("This operation was aborted");
  e.name = "AbortError";
  return e;
}
var init_signals = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/signals.js"() {
    init_connect_error();
    init_code();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/context-values.js
function createContextValues() {
  return {
    get(key4) {
      return key4.id in this ? this[key4.id] : key4.defaultValue;
    },
    set(key4, value) {
      this[key4.id] = value;
      return this;
    },
    delete(key4) {
      delete this[key4.id];
      return this;
    }
  };
}
var init_context_values = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/context-values.js"() {
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/headers.js
var headerContentType, headerUnaryContentLength, headerUnaryEncoding, headerUnaryAcceptEncoding, headerTimeout, headerProtocolVersion, headerUserAgent;
var init_headers = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/headers.js"() {
    headerContentType = "Content-Type";
    headerUnaryContentLength = "Content-Length";
    headerUnaryEncoding = "Content-Encoding";
    headerUnaryAcceptEncoding = "Accept-Encoding";
    headerTimeout = "Connect-Timeout-Ms";
    headerProtocolVersion = "Connect-Protocol-Version";
    headerUserAgent = "User-Agent";
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/create-method-url.js
function createMethodUrl(baseUrl, method) {
  return baseUrl.toString().replace(/\/?$/, `/${method.parent.typeName}/${method.name}`);
}
var init_create_method_url = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/create-method-url.js"() {
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/normalize.js
function normalize(desc, message) {
  return create(desc, message);
}
function normalizeIterable(desc, input2) {
  function transform(result2) {
    if (result2.done === true) {
      return result2;
    }
    return {
      done: result2.done,
      value: normalize(desc, result2.value)
    };
  }
  return {
    [Symbol.asyncIterator]() {
      const it = input2[Symbol.asyncIterator]();
      const res = {
        next: () => it.next().then(transform)
      };
      if (it.throw !== void 0) {
        res.throw = (e) => it.throw(e).then(transform);
      }
      if (it.return !== void 0) {
        res.return = (v) => it.return(v).then(transform);
      }
      return res;
    }
  };
}
var init_normalize = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/normalize.js"() {
    init_esm();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/interceptor.js
function applyInterceptors(next, interceptors) {
  if (!interceptors) {
    return next;
  }
  for (const i of interceptors.concat().reverse()) {
    next = i(next);
  }
  return next;
}
var init_interceptor = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/interceptor.js"() {
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/serialization.js
function getJsonOptions(options2) {
  var _a;
  const o = Object.assign({}, options2);
  (_a = o.ignoreUnknownFields) !== null && _a !== void 0 ? _a : o.ignoreUnknownFields = true;
  return o;
}
function createClientMethodSerializers(method, useBinaryFormat, jsonOptions, binaryOptions) {
  const input2 = useBinaryFormat ? createBinarySerialization(method.input, binaryOptions) : createJsonSerialization(method.input, jsonOptions);
  const output2 = useBinaryFormat ? createBinarySerialization(method.output, binaryOptions) : createJsonSerialization(method.output, jsonOptions);
  return { parse: output2.parse, serialize: input2.serialize };
}
function createBinarySerialization(desc, options2) {
  return {
    parse(data) {
      try {
        return fromBinary(desc, data, options2);
      } catch (e) {
        const m = e instanceof Error ? e.message : String(e);
        throw new ConnectError(`parse binary: ${m}`, Code.Internal);
      }
    },
    serialize(data) {
      try {
        return toBinary(desc, data, options2);
      } catch (e) {
        const m = e instanceof Error ? e.message : String(e);
        throw new ConnectError(`serialize binary: ${m}`, Code.Internal);
      }
    }
  };
}
function createJsonSerialization(desc, options2) {
  var _a, _b;
  const textEncoder = (_a = options2 === null || options2 === void 0 ? void 0 : options2.textEncoder) !== null && _a !== void 0 ? _a : new TextEncoder();
  const textDecoder = (_b = options2 === null || options2 === void 0 ? void 0 : options2.textDecoder) !== null && _b !== void 0 ? _b : new TextDecoder();
  const o = getJsonOptions(options2);
  return {
    parse(data) {
      try {
        const json = textDecoder.decode(data);
        return fromJsonString(desc, json, o);
      } catch (e) {
        throw ConnectError.from(e, Code.InvalidArgument);
      }
    },
    serialize(data) {
      try {
        const json = toJsonString(desc, data, o);
        return textEncoder.encode(json);
      } catch (e) {
        throw ConnectError.from(e, Code.Internal);
      }
    }
  };
}
var init_serialization = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/serialization.js"() {
    init_esm();
    init_connect_error();
    init_code();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/content-type.js
function parseContentType(contentType) {
  const match = contentType === null || contentType === void 0 ? void 0 : contentType.match(contentTypeRegExp);
  if (!match) {
    return void 0;
  }
  const stream = !!match[1];
  const binary = !!match[3];
  return { stream, binary };
}
var contentTypeRegExp, contentTypeUnaryProto, contentTypeUnaryJson, contentTypeStreamProto, contentTypeStreamJson;
var init_content_type = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/content-type.js"() {
    contentTypeRegExp = /^application\/(connect\+)?(?:(json)(?:; ?charset=utf-?8)?|(proto))$/i;
    contentTypeUnaryProto = "application/proto";
    contentTypeUnaryJson = "application/json";
    contentTypeStreamProto = "application/connect+proto";
    contentTypeStreamJson = "application/connect+json";
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/error-json.js
function errorFromJson(jsonValue, metadata, fallback) {
  var _a;
  if (metadata) {
    new Headers(metadata).forEach((value, key4) => fallback.metadata.append(key4, value));
  }
  if (typeof jsonValue !== "object" || jsonValue == null || Array.isArray(jsonValue)) {
    throw fallback;
  }
  let code = fallback.code;
  if ("code" in jsonValue && typeof jsonValue.code === "string") {
    code = (_a = codeFromString(jsonValue.code)) !== null && _a !== void 0 ? _a : code;
  }
  const message = jsonValue.message;
  if (message != null && typeof message !== "string") {
    throw fallback;
  }
  const error2 = new ConnectError(message !== null && message !== void 0 ? message : "", code, metadata);
  error2.isWireError = true;
  if ("details" in jsonValue && Array.isArray(jsonValue.details)) {
    for (const detail of jsonValue.details) {
      if (detail === null || typeof detail != "object" || Array.isArray(detail) || typeof detail.type != "string" || typeof detail.value != "string") {
        throw fallback;
      }
      try {
        error2.details.push({
          type: detail.type,
          value: base64Decode(detail.value),
          debug: detail.debug
        });
      } catch (e) {
        throw fallback;
      }
    }
  }
  return error2;
}
var init_error_json = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/error-json.js"() {
    init_wire();
    init_connect_error();
    init_code_string();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/end-stream.js
function endStreamFromJson(data) {
  const parseErr = new ConnectError("invalid end stream", Code.Unknown);
  let jsonValue;
  try {
    jsonValue = JSON.parse(typeof data == "string" ? data : new TextDecoder().decode(data));
  } catch (e) {
    throw parseErr;
  }
  if (typeof jsonValue != "object" || jsonValue == null || Array.isArray(jsonValue)) {
    throw parseErr;
  }
  const metadata = new Headers();
  if ("metadata" in jsonValue) {
    if (typeof jsonValue.metadata != "object" || jsonValue.metadata == null || Array.isArray(jsonValue.metadata)) {
      throw parseErr;
    }
    for (const [key4, values] of Object.entries(jsonValue.metadata)) {
      if (!Array.isArray(values) || values.some((value) => typeof value != "string")) {
        throw parseErr;
      }
      for (const value of values) {
        metadata.append(key4, value);
      }
    }
  }
  const error2 = "error" in jsonValue && jsonValue.error != null ? errorFromJson(jsonValue.error, metadata, parseErr) : void 0;
  return { metadata, error: error2 };
}
var endStreamFlag;
var init_end_stream = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/end-stream.js"() {
    init_error_json();
    init_connect_error();
    init_code();
    endStreamFlag = 2;
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/http-status.js
function codeFromHttpStatus(httpStatus) {
  switch (httpStatus) {
    case 400:
      return Code.Internal;
    case 401:
      return Code.Unauthenticated;
    case 403:
      return Code.PermissionDenied;
    case 404:
      return Code.Unimplemented;
    case 429:
      return Code.Unavailable;
    case 502:
      return Code.Unavailable;
    case 503:
      return Code.Unavailable;
    case 504:
      return Code.Unavailable;
    default:
      return Code.Unknown;
  }
}
var init_http_status = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/http-status.js"() {
    init_code();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/trailer-mux.js
function trailerDemux(header) {
  const h = new Headers(), t = new Headers();
  header.forEach((value, key4) => {
    if (key4.toLowerCase().startsWith("trailer-")) {
      t.append(key4.substring(8), value);
    } else {
      h.append(key4, value);
    }
  });
  return [h, t];
}
var init_trailer_mux = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/trailer-mux.js"() {
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/version.js
var protocolVersion;
var init_version = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/version.js"() {
    protocolVersion = "1";
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/request-header.js
function requestHeader(methodKind, useBinaryFormat, timeoutMs, userProvidedHeaders, setUserAgent) {
  const result2 = new Headers(userProvidedHeaders !== null && userProvidedHeaders !== void 0 ? userProvidedHeaders : {});
  if (timeoutMs !== void 0) {
    result2.set(headerTimeout, `${timeoutMs}`);
  }
  result2.set(headerContentType, methodKind == "unary" ? useBinaryFormat ? contentTypeUnaryProto : contentTypeUnaryJson : useBinaryFormat ? contentTypeStreamProto : contentTypeStreamJson);
  result2.set(headerProtocolVersion, protocolVersion);
  if (!result2.has(headerUserAgent) && setUserAgent) {
    result2.set(headerUserAgent, "connect-es/2.2.0");
  }
  return result2;
}
var init_request_header = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/request-header.js"() {
    init_headers();
    init_version();
    init_content_type();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/validate-response.js
function validateResponse(methodKind, useBinaryFormat, status3, headers) {
  const mimeType = headers.get(headerContentType);
  const parsedType = parseContentType(mimeType);
  if (status3 !== 200) {
    const errorFromStatus = new ConnectError(`HTTP ${status3}`, codeFromHttpStatus(status3), headers);
    if (methodKind == "unary" && parsedType && !parsedType.binary) {
      return { isUnaryError: true, unaryError: errorFromStatus };
    }
    throw errorFromStatus;
  }
  const allowedContentType = {
    binary: useBinaryFormat,
    stream: methodKind !== "unary"
  };
  if ((parsedType === null || parsedType === void 0 ? void 0 : parsedType.binary) !== allowedContentType.binary || parsedType.stream !== allowedContentType.stream) {
    throw new ConnectError(`unsupported content type ${mimeType}`, parsedType === void 0 ? Code.Unknown : Code.Internal, headers);
  }
  return { isUnaryError: false };
}
var init_validate_response = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/validate-response.js"() {
    init_code();
    init_http_status();
    init_connect_error();
    init_content_type();
    init_headers();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/get-request.js
function encodeMessageForUrl(message, useBase64) {
  if (useBase64) {
    return base64Encode(message, "url");
  }
  return encodeURIComponent(new TextDecoder().decode(message));
}
function transformConnectPostToGetRequest(request, message, useBase64) {
  let query = `?connect=v${protocolVersion}`;
  let compressionQuery = "";
  const compression = request.header.get(headerUnaryEncoding);
  if (compression !== null && compression !== "identity") {
    compressionQuery = "&compression=" + encodeURIComponent(compression);
    useBase64 = true;
  }
  if (useBase64) {
    query += "&base64=1";
  }
  query += compressionQuery;
  const contentType = request.header.get(headerContentType);
  if ((contentType === null || contentType === void 0 ? void 0 : contentType.indexOf(contentTypePrefix)) === 0) {
    query += "&encoding=" + encodeURIComponent(contentType.slice(contentTypePrefix.length));
  }
  query += "&message=" + encodeMessageForUrl(message, useBase64);
  const url = request.url + query;
  const header = new Headers(request.header);
  for (const h of [
    headerProtocolVersion,
    headerContentType,
    headerUnaryContentLength,
    headerUnaryEncoding,
    headerUnaryAcceptEncoding
  ]) {
    header.delete(h);
  }
  return Object.assign(Object.assign({}, request), {
    requestMethod: "GET",
    url,
    header
  });
}
var contentTypePrefix;
var init_get_request = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/get-request.js"() {
    init_wire();
    init_headers();
    init_version();
    contentTypePrefix = "application/";
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/run-call.js
function runUnaryCall(opt) {
  const next = applyInterceptors(opt.next, opt.interceptors);
  const [signal, abort, done] = setupSignal(opt);
  const req = Object.assign(Object.assign({}, opt.req), { message: normalize(opt.req.method.input, opt.req.message), signal });
  return next(req).then((res) => {
    done();
    return res;
  }, abort);
}
function runStreamingCall(opt) {
  const next = applyInterceptors(opt.next, opt.interceptors);
  const [signal, abort, done] = setupSignal(opt);
  const req = Object.assign(Object.assign({}, opt.req), { message: normalizeIterable(opt.req.method.input, opt.req.message), signal });
  let doneCalled = false;
  signal.addEventListener("abort", function() {
    var _a, _b;
    const it = opt.req.message[Symbol.asyncIterator]();
    if (!doneCalled) {
      (_a = it.throw) === null || _a === void 0 ? void 0 : _a.call(it, this.reason).catch(() => {
      });
    }
    (_b = it.return) === null || _b === void 0 ? void 0 : _b.call(it).catch(() => {
    });
  });
  return next(req).then((res) => {
    return Object.assign(Object.assign({}, res), { message: {
      [Symbol.asyncIterator]() {
        const it = res.message[Symbol.asyncIterator]();
        return {
          next() {
            if (!doneCalled && signal.aborted) {
              return abort(getAbortSignalReason(signal));
            }
            return it.next().then((r) => {
              if (r.done == true) {
                doneCalled = true;
                done();
              }
              return r;
            }, abort);
          }
          // We deliberately omit throw/return.
        };
      }
    } });
  }, abort);
}
function setupSignal(opt) {
  const { signal, cleanup } = createDeadlineSignal(opt.timeoutMs);
  const controller = createLinkedAbortController(opt.signal, signal);
  return [
    controller.signal,
    function abort(reason) {
      const e = controller.signal.aborted ? ConnectError.from(getAbortSignalReason(controller.signal), Code.Canceled) : ConnectError.from(reason);
      controller.abort(e);
      cleanup();
      return Promise.reject(e);
    },
    function done() {
      cleanup();
      controller.abort();
    }
  ];
}
var init_run_call = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/run-call.js"() {
    init_interceptor();
    init_connect_error();
    init_signals();
    init_normalize();
    init_code();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/index.js
var init_esm2 = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/index.js"() {
    init_connect_error();
    init_code();
    init_http_headers();
    init_promise_client();
    init_context_values();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/index.js
var init_protocol = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol/index.js"() {
    init_create_method_url();
    init_run_call();
    init_serialization();
    init_envelope();
    init_compression();
  }
});

// demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/index.js
var init_protocol_connect = __esm({
  "demo/web/node_modules/@connectrpc/connect/dist/esm/protocol-connect/index.js"() {
    init_request_header();
    init_end_stream();
    init_error_json();
    init_validate_response();
    init_trailer_mux();
    init_headers();
    init_get_request();
  }
});

// demo/web/node_modules/@connectrpc/connect-web/dist/esm/assert-fetch-api.js
function assertFetchApi() {
  try {
    new Headers();
  } catch (_) {
    throw new Error("connect-web requires the fetch API. Are you running on an old version of Node.js? Node.js is not supported in Connect for Web - please stay tuned for Connect for Node.");
  }
}
var init_assert_fetch_api = __esm({
  "demo/web/node_modules/@connectrpc/connect-web/dist/esm/assert-fetch-api.js"() {
  }
});

// demo/web/node_modules/@connectrpc/connect-web/dist/esm/connect-transport.js
function createConnectTransport(options2) {
  var _a;
  assertFetchApi();
  const useBinaryFormat = (_a = options2.useBinaryFormat) !== null && _a !== void 0 ? _a : false;
  return {
    async unary(method, signal, timeoutMs, header, message, contextValues) {
      const { serialize, parse } = createClientMethodSerializers(method, useBinaryFormat, options2.jsonOptions, options2.binaryOptions);
      timeoutMs = timeoutMs === void 0 ? options2.defaultTimeoutMs : timeoutMs <= 0 ? void 0 : timeoutMs;
      return await runUnaryCall({
        interceptors: options2.interceptors,
        signal,
        timeoutMs,
        req: {
          stream: false,
          service: method.parent,
          method,
          requestMethod: "POST",
          url: createMethodUrl(options2.baseUrl, method),
          header: requestHeader(method.methodKind, useBinaryFormat, timeoutMs, header, false),
          contextValues: contextValues !== null && contextValues !== void 0 ? contextValues : createContextValues(),
          message
        },
        next: async (req) => {
          var _a2;
          const useGet = options2.useHttpGet === true && method.idempotency === MethodOptions_IdempotencyLevel.NO_SIDE_EFFECTS;
          let body2 = null;
          if (useGet) {
            req = transformConnectPostToGetRequest(req, serialize(req.message), useBinaryFormat);
          } else {
            body2 = serialize(req.message);
          }
          const fetch2 = (_a2 = options2.fetch) !== null && _a2 !== void 0 ? _a2 : globalThis.fetch;
          const response = await fetch2(req.url, Object.assign(Object.assign({}, fetchOptions), { method: req.requestMethod, headers: req.header, signal: req.signal, body: body2 }));
          const { isUnaryError, unaryError } = validateResponse(method.methodKind, useBinaryFormat, response.status, response.headers);
          if (isUnaryError) {
            throw errorFromJson(await response.json(), appendHeaders(...trailerDemux(response.headers)), unaryError);
          }
          const [demuxedHeader, demuxedTrailer] = trailerDemux(response.headers);
          return {
            stream: false,
            service: method.parent,
            method,
            header: demuxedHeader,
            message: useBinaryFormat ? parse(new Uint8Array(await response.arrayBuffer())) : fromJson(method.output, await response.json(), getJsonOptions(options2.jsonOptions)),
            trailer: demuxedTrailer
          };
        }
      });
    },
    async stream(method, signal, timeoutMs, header, input2, contextValues) {
      const { serialize, parse } = createClientMethodSerializers(method, useBinaryFormat, options2.jsonOptions, options2.binaryOptions);
      function parseResponseBody(body2, trailerTarget, header2, signal2) {
        return __asyncGenerator3(this, arguments, function* parseResponseBody_1() {
          const reader = createEnvelopeReadableStream(body2).getReader();
          let endStreamReceived = false;
          for (; ; ) {
            const result2 = yield __await3(reader.read());
            if (result2.done) {
              break;
            }
            const { flags, data } = result2.value;
            if ((flags & compressedFlag) === compressedFlag) {
              throw new ConnectError(`protocol error: received unsupported compressed output`, Code.Internal);
            }
            if ((flags & endStreamFlag) === endStreamFlag) {
              endStreamReceived = true;
              const endStream = endStreamFromJson(data);
              if (endStream.error) {
                const error2 = endStream.error;
                header2.forEach((value, key4) => {
                  error2.metadata.append(key4, value);
                });
                throw error2;
              }
              endStream.metadata.forEach((value, key4) => trailerTarget.set(key4, value));
              continue;
            }
            yield yield __await3(parse(data));
          }
          if ("throwIfAborted" in signal2) {
            signal2.throwIfAborted();
          }
          if (!endStreamReceived) {
            throw "missing EndStreamResponse";
          }
        });
      }
      async function createRequestBody(input3) {
        if (method.methodKind != "server_streaming") {
          throw "The fetch API does not support streaming request bodies";
        }
        const r = await input3[Symbol.asyncIterator]().next();
        if (r.done == true) {
          throw "missing request message";
        }
        return encodeEnvelope(0, serialize(r.value));
      }
      timeoutMs = timeoutMs === void 0 ? options2.defaultTimeoutMs : timeoutMs <= 0 ? void 0 : timeoutMs;
      return await runStreamingCall({
        interceptors: options2.interceptors,
        timeoutMs,
        signal,
        req: {
          stream: true,
          service: method.parent,
          method,
          requestMethod: "POST",
          url: createMethodUrl(options2.baseUrl, method),
          header: requestHeader(method.methodKind, useBinaryFormat, timeoutMs, header, false),
          contextValues: contextValues !== null && contextValues !== void 0 ? contextValues : createContextValues(),
          message: input2
        },
        next: async (req) => {
          var _a2;
          const fetch2 = (_a2 = options2.fetch) !== null && _a2 !== void 0 ? _a2 : globalThis.fetch;
          const fRes = await fetch2(req.url, Object.assign(Object.assign({}, fetchOptions), { method: req.requestMethod, headers: req.header, signal: req.signal, body: await createRequestBody(req.message) }));
          validateResponse(method.methodKind, useBinaryFormat, fRes.status, fRes.headers);
          if (fRes.body === null) {
            throw "missing response body";
          }
          const trailer = new Headers();
          const res = Object.assign(Object.assign({}, req), { header: fRes.headers, trailer, message: parseResponseBody(fRes.body, trailer, fRes.headers, req.signal) });
          return res;
        }
      });
    }
  };
}
var __await3, __asyncGenerator3, fetchOptions;
var init_connect_transport = __esm({
  "demo/web/node_modules/@connectrpc/connect-web/dist/esm/connect-transport.js"() {
    init_esm();
    init_esm2();
    init_protocol();
    init_protocol_connect();
    init_assert_fetch_api();
    init_wkt();
    __await3 = function(v) {
      return this instanceof __await3 ? (this.v = v, this) : new __await3(v);
    };
    __asyncGenerator3 = function(thisArg, _arguments, generator) {
      if (!Symbol.asyncIterator) throw new TypeError("Symbol.asyncIterator is not defined.");
      var g = generator.apply(thisArg, _arguments || []), i, q2 = [];
      return i = Object.create((typeof AsyncIterator === "function" ? AsyncIterator : Object).prototype), verb("next"), verb("throw"), verb("return", awaitReturn), i[Symbol.asyncIterator] = function() {
        return this;
      }, i;
      function awaitReturn(f) {
        return function(v) {
          return Promise.resolve(v).then(f, reject);
        };
      }
      function verb(n2, f) {
        if (g[n2]) {
          i[n2] = function(v) {
            return new Promise(function(a, b) {
              q2.push([n2, v, a, b]) > 1 || resume(n2, v);
            });
          };
          if (f) i[n2] = f(i[n2]);
        }
      }
      function resume(n2, v) {
        try {
          step(g[n2](v));
        } catch (e) {
          settle2(q2[0][3], e);
        }
      }
      function step(r) {
        r.value instanceof __await3 ? Promise.resolve(r.value.v).then(fulfill, reject) : settle2(q2[0][2], r);
      }
      function fulfill(value) {
        resume("next", value);
      }
      function reject(value) {
        resume("throw", value);
      }
      function settle2(f, v) {
        if (f(v), q2.shift(), q2.length) resume(q2[0][0], q2[0][1]);
      }
    };
    fetchOptions = {
      redirect: "error"
    };
  }
});

// demo/web/node_modules/@connectrpc/connect-web/dist/esm/index.js
var init_esm3 = __esm({
  "demo/web/node_modules/@connectrpc/connect-web/dist/esm/index.js"() {
    init_connect_transport();
  }
});

// demo/web/src/errors.ts
function codeName(code) {
  const camel = Code[code] ?? String(code);
  let out = "";
  for (const ch of camel) {
    const lower = ch.toLowerCase();
    if (ch !== lower && out) out += "_";
    out += lower;
  }
  return out;
}
function cancelled(e) {
  if (e instanceof Error && e.name === "AbortError") return true;
  return e instanceof ConnectError && e.code === Code.Canceled;
}
function declined(e) {
  if (!(e instanceof ConnectError)) return false;
  return ASKED_TOO_MUCH.includes(e.code);
}
function declinedOver(e, part3) {
  return declined(e) && unprefixed(e.rawMessage).startsWith(part3);
}
function unprefixed(message) {
  const at = message.indexOf(": ");
  if (at < 0 || !message.startsWith("TURBO_E_")) return message;
  const head2 = message.slice(0, at);
  const space3 = head2.indexOf(" ");
  const code = space3 < 0 ? head2 : head2.slice(0, space3);
  for (const ch of code) {
    const ok = ch === "_" || ch >= "A" && ch <= "Z" || ch >= "0" && ch <= "9";
    if (!ok) return message;
  }
  if (space3 >= 0) {
    const field3 = head2.slice(space3 + 1);
    if (!field3.startsWith("field ")) return message;
    const digits = field3.slice("field ".length);
    if (!digits || [...digits].some((ch) => ch < "0" || ch > "9")) return message;
  }
  return message.slice(at + 2);
}
function sentence(message) {
  const m = message.trim();
  if (!m) return "";
  const first = String.fromCodePoint(m.codePointAt(0));
  const rest2 = m.slice(first.length);
  const last4 = m[m.length - 1];
  return first.toUpperCase() + rest2 + (last4 === "." || last4 === "!" || last4 === "?" ? "" : ".");
}
function emptyField(message) {
  for (const end of EMPTY_ENDS) {
    if (!message.endsWith(end)) continue;
    const field3 = message.slice(0, message.length - end.length);
    return EMPTY[field3.slice(field3.lastIndexOf(".") + 1)] ?? "";
  }
  return "";
}
function plain(code, message) {
  switch (code) {
    case Code.PermissionDenied: {
      const at = message.indexOf(" is not on the demo's allowlist");
      if (at > 0) return `The demo does not forward this write. Start it with --allow ${message.slice(message.startsWith("/") ? 1 : 0, at)}`;
      if (message.includes("without --user")) return "This acts for a user. Start the demo with --user NAME.";
      return message ? `Not allowed: ${sentence(message)}` : "Not allowed.";
    }
    case Code.Unauthenticated:
      if (message === "the bearer token is wrong") {
        return "This workbench rejected the token. Enter the token configured for this workbench.";
      }
      return "Enter the bearer token configured by the person who started this workbench.";
    case Code.Unimplemented:
      return message ? `Not served: ${sentence(message)}` : "The server does not serve this call.";
    case Code.Unavailable:
      return "The server is not reachable through the demo.";
    case Code.DeadlineExceeded:
      return "The call took too long and was stopped.";
    case Code.InvalidArgument:
    case Code.FailedPrecondition:
    case Code.NotFound:
    case Code.AlreadyExists:
    case Code.OutOfRange:
    case Code.ResourceExhausted:
      return emptyField(message) || sentence(message) || `The server refused the call (${codeName(code)}).`;
    default:
      return sentence(message) || `The call failed (${codeName(code)}).`;
  }
}
function explain(e) {
  if (cancelled(e)) return { text: "Cancelled.", details: "" };
  if (!(e instanceof ConnectError)) {
    const m = e instanceof Error ? e.message : String(e);
    if (e instanceof TypeError) return { text: "The demo did not answer.", details: m };
    return { text: m, details: "" };
  }
  const message = unprefixed(e.rawMessage);
  const parts = [codeName(e.code)];
  const tc = e.metadata.get("turbo-code");
  const tf = e.metadata.get("turbo-field");
  if (tc) parts.push(`turbo-code ${tc}`);
  if (tf && tf !== "0") parts.push(`field ${tf}`);
  return { text: plain(e.code, message), details: `${parts.join(", ")}: ${e.rawMessage}` };
}
var ASKED_TOO_MUCH, EMPTY, EMPTY_ENDS;
var init_errors = __esm({
  "demo/web/src/errors.ts"() {
    "use strict";
    init_esm2();
    ASKED_TOO_MUCH = [Code.InvalidArgument, Code.FailedPrecondition, Code.NotFound, Code.OutOfRange, Code.ResourceExhausted];
    EMPTY = {
      index_name: "Pick or create an index first.",
      natural_query: "Enter something to search for.",
      query: "Enter a query.",
      text: "Enter some text first.",
      name: "Enter a name.",
      bundle: "Give the bundle's path on the server.",
      collection_name: "Name the collection.",
      teacher: "Pick a teacher model.",
      model: "Pick a model.",
      model_name: "Pick a model.",
      artifact_id: "Pick an artifact.",
      graph: "Analyze a document first.",
      labels: "Enter at least one label."
    };
    EMPTY_ENDS = [" must not be empty", " is required", " is empty", " must be set"];
  }
});

// demo/web/src/gen/open_inference_grpc_pb.ts
var file_open_inference_grpc, ModelInferRequestSchema, InferParameterSchema, GRPCInferenceService;
var init_open_inference_grpc_pb = __esm({
  "demo/web/src/gen/open_inference_grpc_pb.ts"() {
    "use strict";
    init_codegenv2();
    file_open_inference_grpc = /* @__PURE__ */ fileDesc("ChlvcGVuX2luZmVyZW5jZV9ncnBjLnByb3RvEglpbmZlcmVuY2UiEwoRU2VydmVyTGl2ZVJlcXVlc3QiIgoSU2VydmVyTGl2ZVJlc3BvbnNlEgwKBGxpdmUYASABKAgiFAoSU2VydmVyUmVhZHlSZXF1ZXN0IiQKE1NlcnZlclJlYWR5UmVzcG9uc2USDQoFcmVhZHkYASABKAgiMgoRTW9kZWxSZWFkeVJlcXVlc3QSDAoEbmFtZRgBIAEoCRIPCgd2ZXJzaW9uGAIgASgJIiMKEk1vZGVsUmVhZHlSZXNwb25zZRINCgVyZWFkeRgBIAEoCCIXChVTZXJ2ZXJNZXRhZGF0YVJlcXVlc3QiSwoWU2VydmVyTWV0YWRhdGFSZXNwb25zZRIMCgRuYW1lGAEgASgJEg8KB3ZlcnNpb24YAiABKAkSEgoKZXh0ZW5zaW9ucxgDIAMoCSI1ChRNb2RlbE1ldGFkYXRhUmVxdWVzdBIMCgRuYW1lGAEgASgJEg8KB3ZlcnNpb24YAiABKAkihgMKFU1vZGVsTWV0YWRhdGFSZXNwb25zZRIMCgRuYW1lGAEgASgJEhAKCHZlcnNpb25zGAIgAygJEhAKCHBsYXRmb3JtGAMgASgJEj8KBmlucHV0cxgEIAMoCzIvLmluZmVyZW5jZS5Nb2RlbE1ldGFkYXRhUmVzcG9uc2UuVGVuc29yTWV0YWRhdGESQAoHb3V0cHV0cxgFIAMoCzIvLmluZmVyZW5jZS5Nb2RlbE1ldGFkYXRhUmVzcG9uc2UuVGVuc29yTWV0YWRhdGESRAoKcHJvcGVydGllcxgGIAMoCzIwLmluZmVyZW5jZS5Nb2RlbE1ldGFkYXRhUmVzcG9uc2UuUHJvcGVydGllc0VudHJ5Gj8KDlRlbnNvck1ldGFkYXRhEgwKBG5hbWUYASABKAkSEAoIZGF0YXR5cGUYAiABKAkSDQoFc2hhcGUYAyADKAMaMQoPUHJvcGVydGllc0VudHJ5EgsKA2tleRgBIAEoCRINCgV2YWx1ZRgCIAEoCToCOAEi7gYKEU1vZGVsSW5mZXJSZXF1ZXN0EhIKCm1vZGVsX25hbWUYASABKAkSFQoNbW9kZWxfdmVyc2lvbhgCIAEoCRIKCgJpZBgDIAEoCRJACgpwYXJhbWV0ZXJzGAQgAygLMiwuaW5mZXJlbmNlLk1vZGVsSW5mZXJSZXF1ZXN0LlBhcmFtZXRlcnNFbnRyeRI9CgZpbnB1dHMYBSADKAsyLS5pbmZlcmVuY2UuTW9kZWxJbmZlclJlcXVlc3QuSW5mZXJJbnB1dFRlbnNvchJICgdvdXRwdXRzGAYgAygLMjcuaW5mZXJlbmNlLk1vZGVsSW5mZXJSZXF1ZXN0LkluZmVyUmVxdWVzdGVkT3V0cHV0VGVuc29yEhoKEnJhd19pbnB1dF9jb250ZW50cxgHIAMoDBqUAgoQSW5mZXJJbnB1dFRlbnNvchIMCgRuYW1lGAEgASgJEhAKCGRhdGF0eXBlGAIgASgJEg0KBXNoYXBlGAMgAygDElEKCnBhcmFtZXRlcnMYBCADKAsyPS5pbmZlcmVuY2UuTW9kZWxJbmZlclJlcXVlc3QuSW5mZXJJbnB1dFRlbnNvci5QYXJhbWV0ZXJzRW50cnkSMAoIY29udGVudHMYBSABKAsyHi5pbmZlcmVuY2UuSW5mZXJUZW5zb3JDb250ZW50cxpMCg9QYXJhbWV0ZXJzRW50cnkSCwoDa2V5GAEgASgJEigKBXZhbHVlGAIgASgLMhkuaW5mZXJlbmNlLkluZmVyUGFyYW1ldGVyOgI4ARrVAQoaSW5mZXJSZXF1ZXN0ZWRPdXRwdXRUZW5zb3ISDAoEbmFtZRgBIAEoCRJbCgpwYXJhbWV0ZXJzGAIgAygLMkcuaW5mZXJlbmNlLk1vZGVsSW5mZXJSZXF1ZXN0LkluZmVyUmVxdWVzdGVkT3V0cHV0VGVuc29yLlBhcmFtZXRlcnNFbnRyeRpMCg9QYXJhbWV0ZXJzRW50cnkSCwoDa2V5GAEgASgJEigKBXZhbHVlGAIgASgLMhkuaW5mZXJlbmNlLkluZmVyUGFyYW1ldGVyOgI4ARpMCg9QYXJhbWV0ZXJzRW50cnkSCwoDa2V5GAEgASgJEigKBXZhbHVlGAIgASgLMhkuaW5mZXJlbmNlLkluZmVyUGFyYW1ldGVyOgI4ASLVBAoSTW9kZWxJbmZlclJlc3BvbnNlEhIKCm1vZGVsX25hbWUYASABKAkSFQoNbW9kZWxfdmVyc2lvbhgCIAEoCRIKCgJpZBgDIAEoCRJBCgpwYXJhbWV0ZXJzGAQgAygLMi0uaW5mZXJlbmNlLk1vZGVsSW5mZXJSZXNwb25zZS5QYXJhbWV0ZXJzRW50cnkSQAoHb3V0cHV0cxgFIAMoCzIvLmluZmVyZW5jZS5Nb2RlbEluZmVyUmVzcG9uc2UuSW5mZXJPdXRwdXRUZW5zb3ISGwoTcmF3X291dHB1dF9jb250ZW50cxgGIAMoDBqXAgoRSW5mZXJPdXRwdXRUZW5zb3ISDAoEbmFtZRgBIAEoCRIQCghkYXRhdHlwZRgCIAEoCRINCgVzaGFwZRgDIAMoAxJTCgpwYXJhbWV0ZXJzGAQgAygLMj8uaW5mZXJlbmNlLk1vZGVsSW5mZXJSZXNwb25zZS5JbmZlck91dHB1dFRlbnNvci5QYXJhbWV0ZXJzRW50cnkSMAoIY29udGVudHMYBSABKAsyHi5pbmZlcmVuY2UuSW5mZXJUZW5zb3JDb250ZW50cxpMCg9QYXJhbWV0ZXJzRW50cnkSCwoDa2V5GAEgASgJEigKBXZhbHVlGAIgASgLMhkuaW5mZXJlbmNlLkluZmVyUGFyYW1ldGVyOgI4ARpMCg9QYXJhbWV0ZXJzRW50cnkSCwoDa2V5GAEgASgJEigKBXZhbHVlGAIgASgLMhkuaW5mZXJlbmNlLkluZmVyUGFyYW1ldGVyOgI4ASKZAQoOSW5mZXJQYXJhbWV0ZXISFAoKYm9vbF9wYXJhbRgBIAEoCEgAEhUKC2ludDY0X3BhcmFtGAIgASgDSAASFgoMc3RyaW5nX3BhcmFtGAMgASgJSAASFgoMZG91YmxlX3BhcmFtGAQgASgBSAASFgoMdWludDY0X3BhcmFtGAUgASgESABCEgoQcGFyYW1ldGVyX2Nob2ljZSLQAQoTSW5mZXJUZW5zb3JDb250ZW50cxIVCg1ib29sX2NvbnRlbnRzGAEgAygIEhQKDGludF9jb250ZW50cxgCIAMoBRIWCg5pbnQ2NF9jb250ZW50cxgDIAMoAxIVCg11aW50X2NvbnRlbnRzGAQgAygNEhcKD3VpbnQ2NF9jb250ZW50cxgFIAMoBBIVCg1mcDMyX2NvbnRlbnRzGAYgAygCEhUKDWZwNjRfY29udGVudHMYByADKAESFgoOYnl0ZXNfY29udGVudHMYCCADKAwy/AMKFEdSUENJbmZlcmVuY2VTZXJ2aWNlEksKClNlcnZlckxpdmUSHC5pbmZlcmVuY2UuU2VydmVyTGl2ZVJlcXVlc3QaHS5pbmZlcmVuY2UuU2VydmVyTGl2ZVJlc3BvbnNlIgASTgoLU2VydmVyUmVhZHkSHS5pbmZlcmVuY2UuU2VydmVyUmVhZHlSZXF1ZXN0Gh4uaW5mZXJlbmNlLlNlcnZlclJlYWR5UmVzcG9uc2UiABJLCgpNb2RlbFJlYWR5EhwuaW5mZXJlbmNlLk1vZGVsUmVhZHlSZXF1ZXN0Gh0uaW5mZXJlbmNlLk1vZGVsUmVhZHlSZXNwb25zZSIAElcKDlNlcnZlck1ldGFkYXRhEiAuaW5mZXJlbmNlLlNlcnZlck1ldGFkYXRhUmVxdWVzdBohLmluZmVyZW5jZS5TZXJ2ZXJNZXRhZGF0YVJlc3BvbnNlIgASVAoNTW9kZWxNZXRhZGF0YRIfLmluZmVyZW5jZS5Nb2RlbE1ldGFkYXRhUmVxdWVzdBogLmluZmVyZW5jZS5Nb2RlbE1ldGFkYXRhUmVzcG9uc2UiABJLCgpNb2RlbEluZmVyEhwuaW5mZXJlbmNlLk1vZGVsSW5mZXJSZXF1ZXN0Gh0uaW5mZXJlbmNlLk1vZGVsSW5mZXJSZXNwb25zZSIAYgZwcm90bzM");
    ModelInferRequestSchema = /* @__PURE__ */ messageDesc(file_open_inference_grpc, 10);
    InferParameterSchema = /* @__PURE__ */ messageDesc(file_open_inference_grpc, 12);
    GRPCInferenceService = /* @__PURE__ */ serviceDesc(file_open_inference_grpc, 0);
  }
});

// demo/web/src/gen/turbo_demo_pb.ts
var file_turbo_demo, DemoService;
var init_turbo_demo_pb = __esm({
  "demo/web/src/gen/turbo_demo_pb.ts"() {
    "use strict";
    init_codegenv2();
    file_turbo_demo = /* @__PURE__ */ fileDesc("ChB0dXJib19kZW1vLnByb3RvEg10dXJiby5kZW1vLnYxIhEKD0Rlc2NyaWJlUmVxdWVzdCI+ChBEZXNjcmliZVJlc3BvbnNlEhgKEGZvcndhcmRlZF93cml0ZXMYASADKAkSEAoIaGFzX3VzZXIYAiABKAgyWgoLRGVtb1NlcnZpY2USSwoIRGVzY3JpYmUSHi50dXJiby5kZW1vLnYxLkRlc2NyaWJlUmVxdWVzdBofLnR1cmJvLmRlbW8udjEuRGVzY3JpYmVSZXNwb25zZWIGcHJvdG8z");
    DemoService = /* @__PURE__ */ serviceDesc(file_turbo_demo, 0);
  }
});

// demo/web/src/gen/turbo_search_pb.ts
var file_turbo_search, IndexDocumentRequestSchema, VectorStorageKind, DistanceMetric, TurboSearchService;
var init_turbo_search_pb = __esm({
  "demo/web/src/gen/turbo_search_pb.ts"() {
    "use strict";
    init_codegenv2();
    file_turbo_search = /* @__PURE__ */ fileDesc("ChJ0dXJib19zZWFyY2gucHJvdG8SD3R1cmJvLnNlYXJjaC52MSI9Cg1Nb2RlbElkZW50aXR5EgoKAmlkGAEgASgJEhAKCHJldmlzaW9uGAIgASgJEg4KBnNoYTI1NhgDIAEoCSKCAQoJU3BhY2VTcGVjEi0KBW1vZGVsGAEgASgLMh4udHVyYm8uc2VhcmNoLnYxLk1vZGVsSWRlbnRpdHkSCwoDZGltGAIgASgNEjkKDW5vcm1hbGl6YXRpb24YAyABKA4yIi50dXJiby5zZWFyY2gudjEuTm9ybWFsaXphdGlvbk1vZGUiqQIKCUluZGV4U3BlYxISCgppbmRleF9uYW1lGAEgASgJEikKBXNwYWNlGAIgASgLMhoudHVyYm8uc2VhcmNoLnYxLlNwYWNlU3BlYxIvCgZtZXRyaWMYAyABKA4yHy50dXJiby5zZWFyY2gudjEuRGlzdGFuY2VNZXRyaWMSMwoHc3RvcmFnZRgEIAEoDjIiLnR1cmJvLnNlYXJjaC52MS5WZWN0b3JTdG9yYWdlS2luZBISCgpxdWFudF9iaXRzGAUgASgNEhcKD3F1YW50X2NhbGlicmF0ZRgGIAEoCBIXCg9jb2xsZWN0aW9uX25hbWUYByABKAkSFAoMZW1iZWRfYnVuZGxlGAggASgJEhsKE2NodW5rX2J1ZGdldF90b2tlbnMYCSABKA0i7wIKDEluZGV4U3VtbWFyeRISCgppbmRleF9uYW1lGAEgASgJEikKBXNwYWNlGAIgASgLMhoudHVyYm8uc2VhcmNoLnYxLlNwYWNlU3BlYxIvCgZtZXRyaWMYAyABKA4yHy50dXJiby5zZWFyY2gudjEuRGlzdGFuY2VNZXRyaWMSMwoHc3RvcmFnZRgEIAEoDjIiLnR1cmJvLnNlYXJjaC52MS5WZWN0b3JTdG9yYWdlS2luZBISCgpxdWFudF9iaXRzGAUgASgNEg4KBnNlYWxlZBgGIAEoCBIWCg5kb2N1bWVudF9jb3VudBgHIAEoDRITCgtjaHVua19jb3VudBgIIAEoDRIXCg9kZW5zZV9yb3dfY291bnQYCSABKA0SGAoQc3BhcnNlX3Jvd19jb3VudBgKIAEoDRIdChV0b2tlbl9jYW5kaWRhdGVfY291bnQYCyABKA0SFwoPY29sbGVjdGlvbl9uYW1lGAwgASgJIkkKGFNlYXJjaFByb3ZpZGVyRGVzY3JpcHRvchIKCgJpZBgBIAEoCRIMCgRraW5kGAIgASgJEhMKC2Rlc2NyaXB0aW9uGAMgASgJIhwKGkxpc3RTZWFyY2hQcm92aWRlcnNSZXF1ZXN0IlsKG0xpc3RTZWFyY2hQcm92aWRlcnNSZXNwb25zZRI8Cglwcm92aWRlcnMYASADKAsyKS50dXJiby5zZWFyY2gudjEuU2VhcmNoUHJvdmlkZXJEZXNjcmlwdG9yIhQKEkxpc3RJbmRleGVzUmVxdWVzdCJFChNMaXN0SW5kZXhlc1Jlc3BvbnNlEi4KB2luZGV4ZXMYASADKAsyHS50dXJiby5zZWFyY2gudjEuSW5kZXhTdW1tYXJ5IlYKEkNyZWF0ZUluZGV4UmVxdWVzdBIoCgRzcGVjGAEgASgLMhoudHVyYm8uc2VhcmNoLnYxLkluZGV4U3BlYxIWCg5sb2FkX2Zyb21fcGF0aBgCIAEoCSJFChNDcmVhdGVJbmRleFJlc3BvbnNlEi4KB3N1bW1hcnkYASABKAsyHS50dXJiby5zZWFyY2gudjEuSW5kZXhTdW1tYXJ5IigKEkRlbGV0ZUluZGV4UmVxdWVzdBISCgppbmRleF9uYW1lGAEgASgJIhUKE0RlbGV0ZUluZGV4UmVzcG9uc2UifgoQU3BhcnNlRW50cnlQcm90bxIPCgd0ZXJtX2lkGAEgASgNEhEKCXRlcm1fdGV4dBgCIAEoCRIOCgZ3ZWlnaHQYAyABKAISEgoKc3Bhbl9zdGFydBgEIAEoDRIQCghzcGFuX2VuZBgFIAEoDRIQCghoYXNfc3BhbhgGIAEoCCJaChBUb2tlblZlY3RvcklucHV0Eg4KBnZhbHVlcxgBIAMoAhISCgpzcGFuX3N0YXJ0GAIgASgNEhAKCHNwYW5fZW5kGAMgASgNEhAKCGhhc19zcGFuGAQgASgIIlQKFFBhZ2VCb3VuZGluZ0JveFByb3RvEgwKBHBhZ2UYASABKA0SCgoCeDAYAiABKAISCgoCeTAYAyABKAISCgoCeDEYBCABKAISCgoCeTEYBSABKAIieAoOTGF5b3V0Qm94SW5wdXQSKAoEc3BhbhgBIAEoCzIaLnR1cmJvLnNlYXJjaC52MS5TcGFuUHJvdG8SDAoEcGFnZRgCIAEoDRIKCgJ4MBgDIAEoAhIKCgJ5MBgEIAEoAhIKCgJ4MRgFIAEoAhIKCgJ5MRgGIAEoAiKLBAoKQ2h1bmtJbnB1dBIQCghjaHVua19pZBgBIAEoCRISCgpsZXZlbF9raW5kGAIgASgJEhIKCnNwYW5fc3RhcnQYAyABKA0SEAoIc3Bhbl9lbmQYBCABKA0SFAoMcGFyZW50X3N0YXJ0GAUgASgNEhIKCnBhcmVudF9lbmQYBiABKA0SEgoKaGFzX3BhcmVudBgHIAEoCBIUCgxkZW5zZV92ZWN0b3IYCCADKAISNwoMc3BhcnNlX3Rlcm1zGAkgAygLMiEudHVyYm8uc2VhcmNoLnYxLlNwYXJzZUVudHJ5UHJvdG8SOAoNdG9rZW5fdmVjdG9ycxgKIAMoCzIhLnR1cmJvLnNlYXJjaC52MS5Ub2tlblZlY3RvcklucHV0Ej8KCmF0dHJpYnV0ZXMYCyADKAsyKy50dXJiby5zZWFyY2gudjEuQ2h1bmtJbnB1dC5BdHRyaWJ1dGVzRW50cnkSEgoKcGFnZV9zdGFydBgMIAEoDRIQCghwYWdlX2VuZBgNIAEoDRIVCg1oYXNfcGFnZV9zcGFuGA4gASgIEjkKCnBhZ2VfYm94ZXMYDyADKAsyJS50dXJiby5zZWFyY2gudjEuUGFnZUJvdW5kaW5nQm94UHJvdG8aMQoPQXR0cmlidXRlc0VudHJ5EgsKA2tleRgBIAEoCRINCgV2YWx1ZRgCIAEoCToCOAEiuQIKFEluZGV4RG9jdW1lbnRSZXF1ZXN0EhIKCmluZGV4X25hbWUYASABKAkSDgoGZG9jX2lkGAIgASgJEgwKBHRleHQYAyABKAkSDQoFZ3JhcGgYBCABKAwSKwoGY2h1bmtzGAUgAygLMhsudHVyYm8uc2VhcmNoLnYxLkNodW5rSW5wdXQSSQoKYXR0cmlidXRlcxgGIAMoCzI1LnR1cmJvLnNlYXJjaC52MS5JbmRleERvY3VtZW50UmVxdWVzdC5BdHRyaWJ1dGVzRW50cnkSNQoMbGF5b3V0X2JveGVzGAcgAygLMh8udHVyYm8uc2VhcmNoLnYxLkxheW91dEJveElucHV0GjEKD0F0dHJpYnV0ZXNFbnRyeRILCgNrZXkYASABKAkSDQoFdmFsdWUYAiABKAk6AjgBIpYBChZJbmRleERvY3VtZW50c1Jlc3BvbnNlEhIKCmluZGV4X25hbWUYASABKAkSGQoRaW5kZXhlZF9kb2N1bWVudHMYAiABKA0SFgoOaW5kZXhlZF9jaHVua3MYAyABKA0SNQoFZHJpZnQYBCABKAsyJi50dXJiby5zZWFyY2gudjEuVm9jYWJ1bGFyeURyaWZ0UmVwb3J0InoKDlNlbWFudGljQ2xhdXNlEhQKDHF1ZXJ5X3ZlY3RvchgBIAMoAhIvCgtxdWVyeV9zcGFjZRgCIAEoCzIaLnR1cmJvLnNlYXJjaC52MS5TcGFjZVNwZWMSEgoKcXVlcnlfdGV4dBgDIAEoCRINCgV0b3BfaxgEIAEoDSJYCgpUZXJtQ2xhdXNlEg0KBXRlcm1zGAEgAygJEiwKBG1vZGUYAiABKA4yHi50dXJiby5zZWFyY2gudjEuVGVybU1hdGNoTW9kZRINCgV0b3BfaxgDIAEoDSI6CgxQaHJhc2VDbGF1c2USDQoFdGVybXMYASADKAkSDAoEc2xvcBgCIAEoDRINCgV0b3BfaxgDIAEoDSJVCgxTcGFyc2VDbGF1c2USNgoLcXVlcnlfdGVybXMYASADKAsyIS50dXJiby5zZWFyY2gudjEuU3BhcnNlRW50cnlQcm90bxINCgV0b3BfaxgCIAEoDSJ0ChVMYXRlSW50ZXJhY3Rpb25DbGF1c2USGwoTcXVlcnlfdG9rZW5fdmVjdG9ycxgBIAMoAhIvCgtxdWVyeV9zcGFjZRgCIAEoCzIaLnR1cmJvLnNlYXJjaC52MS5TcGFjZVNwZWMSDQoFdG9wX2sYAyABKA0ivwEKDEZpbHRlckNsYXVzZRIOCgZkb2NfaWQYASABKAkSEgoKbGV2ZWxfa2luZBgCIAEoCRJBCgphdHRyaWJ1dGVzGAMgAygLMi0udHVyYm8uc2VhcmNoLnYxLkZpbHRlckNsYXVzZS5BdHRyaWJ1dGVzRW50cnkSFQoNY29udGFpbnNfdGV4dBgEIAEoCRoxCg9BdHRyaWJ1dGVzRW50cnkSCwoDa2V5GAEgASgJEg0KBXZhbHVlGAIgASgJOgI4ASJHCgtCb29zdENsYXVzZRIpCgVjaGlsZBgBIAEoCzIaLnR1cmJvLnNlYXJjaC52MS5RdWVyeU5vZGUSDQoFYm9vc3QYAiABKAIipQEKCkpvaW5DbGF1c2USKQoCb3AYASABKA4yHS50dXJiby5zZWFyY2gudjEuSm9pbk9wZXJhdG9yEi8KBmZ1c2lvbhgCIAEoDjIfLnR1cmJvLnNlYXJjaC52MS5GdXNpb25TdHJhdGVneRIsCghjaGlsZHJlbhgDIAMoCzIaLnR1cmJvLnNlYXJjaC52MS5RdWVyeU5vZGUSDQoFcnJmX2sYBCABKAIiqgMKCVF1ZXJ5Tm9kZRIzCghzZW1hbnRpYxgBIAEoCzIfLnR1cmJvLnNlYXJjaC52MS5TZW1hbnRpY0NsYXVzZUgAEisKBHRlcm0YAiABKAsyGy50dXJiby5zZWFyY2gudjEuVGVybUNsYXVzZUgAEi8KBnBocmFzZRgDIAEoCzIdLnR1cmJvLnNlYXJjaC52MS5QaHJhc2VDbGF1c2VIABIvCgZzcGFyc2UYBCABKAsyHS50dXJiby5zZWFyY2gudjEuU3BhcnNlQ2xhdXNlSAASQgoQbGF0ZV9pbnRlcmFjdGlvbhgFIAEoCzImLnR1cmJvLnNlYXJjaC52MS5MYXRlSW50ZXJhY3Rpb25DbGF1c2VIABIvCgZmaWx0ZXIYBiABKAsyHS50dXJiby5zZWFyY2gudjEuRmlsdGVyQ2xhdXNlSAASLQoFYm9vc3QYByABKAsyHC50dXJiby5zZWFyY2gudjEuQm9vc3RDbGF1c2VIABIrCgRqb2luGAggASgLMhsudHVyYm8uc2VhcmNoLnYxLkpvaW5DbGF1c2VIAEIICgZjbGF1c2UiQQoTUGFyZW50RXhwYW5zaW9uU3BlYxIPCgdlbmFibGVkGAEgASgIEhkKEW1heF9wYXJlbnRfdG9rZW5zGAIgASgNIpYCCg1TZWFyY2hSZXF1ZXN0EhIKCmluZGV4X25hbWUYASABKAkSFQoNbmF0dXJhbF9xdWVyeRgCIAEoCRItCglxdWVyeV9hc3QYAyABKAsyGi50dXJiby5zZWFyY2gudjEuUXVlcnlOb2RlEhQKDHF1ZXJ5X3ZlY3RvchgEIAMoAhIvCgtxdWVyeV9zcGFjZRgFIAEoCzIaLnR1cmJvLnNlYXJjaC52MS5TcGFjZVNwZWMSDQoFdG9wX2sYBiABKA0SPgoQcGFyZW50X2V4cGFuc2lvbhgHIAEoCzIkLnR1cmJvLnNlYXJjaC52MS5QYXJlbnRFeHBhbnNpb25TcGVjEhUKDXJlcmFua19idW5kbGUYCCABKAkiJwoJU3BhblByb3RvEg0KBXN0YXJ0GAEgASgNEgsKA2VuZBgCIAEoDSJlCgtNYXRjaGVkU3BhbhIOCgZzb3VyY2UYASABKAkSDQoFbGFiZWwYAiABKAkSKAoEc3BhbhgDIAEoCzIaLnR1cmJvLnNlYXJjaC52MS5TcGFuUHJvdG8SDQoFc2NvcmUYBCABKAIiyAEKEENodW5rQXR0cmlidXRpb24SMwoNbWF0Y2hlZF9zcGFucxgBIAMoCzIcLnR1cmJvLnNlYXJjaC52MS5NYXRjaGVkU3BhbhJKCg1zaWduYWxfc2NvcmVzGAIgAygLMjMudHVyYm8uc2VhcmNoLnYxLkNodW5rQXR0cmlidXRpb24uU2lnbmFsU2NvcmVzRW50cnkaMwoRU2lnbmFsU2NvcmVzRW50cnkSCwoDa2V5GAEgASgJEg0KBXZhbHVlGAIgASgCOgI4ASKLBAoJU2VhcmNoSGl0EhAKCGNodW5rX2lkGAEgASgJEg4KBmRvY19pZBgCIAEoCRISCgpsZXZlbF9raW5kGAMgASgJEg0KBXNjb3JlGAQgASgCEi4KCmNodW5rX3NwYW4YBSABKAsyGi50dXJiby5zZWFyY2gudjEuU3BhblByb3RvEi8KC3BhcmVudF9zcGFuGAYgASgLMhoudHVyYm8uc2VhcmNoLnYxLlNwYW5Qcm90bxISCgpoYXNfcGFyZW50GAcgASgIEgwKBHRleHQYCCABKAkSEwoLcGFyZW50X3RleHQYCSABKAkSNgoLYXR0cmlidXRpb24YCiABKAsyIS50dXJiby5zZWFyY2gudjEuQ2h1bmtBdHRyaWJ1dGlvbhI+CgphdHRyaWJ1dGVzGAsgAygLMioudHVyYm8uc2VhcmNoLnYxLlNlYXJjaEhpdC5BdHRyaWJ1dGVzRW50cnkSEgoKcGFnZV9zdGFydBgMIAEoDRIQCghwYWdlX2VuZBgNIAEoDRIVCg1oYXNfcGFnZV9zcGFuGA4gASgIEjkKCnBhZ2VfYm94ZXMYDyADKAsyJS50dXJiby5zZWFyY2gudjEuUGFnZUJvdW5kaW5nQm94UHJvdG8aMQoPQXR0cmlidXRlc0VudHJ5EgsKA2tleRgBIAEoCRINCgV2YWx1ZRgCIAEoCToCOAEiWAoLSGVhdFNlZ21lbnQSKAoEc3BhbhgBIAEoCzIaLnR1cmJvLnNlYXJjaC52MS5TcGFuUHJvdG8SDQoFc2NvcmUYAiABKAISEAoIY2h1bmtfaWQYAyABKAkiYQoMRG9jdW1lbnRIZWF0Eg4KBmRvY19pZBgBIAEoCRIRCgltYXhfc2NvcmUYAiABKAISLgoIc2VnbWVudHMYAyADKAsyHC50dXJiby5zZWFyY2gudjEuSGVhdFNlZ21lbnQiXwoURXh0cmFjdGVkRmlsdGVyUHJvdG8SDAoEa2luZBgBIAEoCRIPCgdzdW1tYXJ5GAIgASgJEigKBHNwYW4YAyABKAsyGi50dXJiby5zZWFyY2gudjEuU3BhblByb3RvIugBCg5TZWFyY2hSZXNwb25zZRIWCg5yZXNvbHZlZF9pbmRleBgBIAEoCRIoCgRoaXRzGAIgAygLMhoudHVyYm8uc2VhcmNoLnYxLlNlYXJjaEhpdBI0Cg1kb2N1bWVudF9oZWF0GAMgAygLMh0udHVyYm8uc2VhcmNoLnYxLkRvY3VtZW50SGVhdBIcChRhbmFseXplZF9xdWVyeV90ZXJtcxgEIAMoCRJAChFleHRyYWN0ZWRfZmlsdGVycxgFIAMoCzIlLnR1cmJvLnNlYXJjaC52MS5FeHRyYWN0ZWRGaWx0ZXJQcm90byI3ChNQZXJzaXN0SW5kZXhSZXF1ZXN0EhIKCmluZGV4X25hbWUYASABKAkSDAoEcGF0aBgCIAEoCSJBChRQZXJzaXN0SW5kZXhSZXNwb25zZRISCgppbmRleF9uYW1lGAEgASgJEhUKDWJ5dGVzX3dyaXR0ZW4YAiABKAQiJgoQU2VhbEluZGV4UmVxdWVzdBISCgppbmRleF9uYW1lGAEgASgJIkMKEVNlYWxJbmRleFJlc3BvbnNlEi4KB3N1bW1hcnkYASABKAsyHS50dXJiby5zZWFyY2gudjEuSW5kZXhTdW1tYXJ5ImsKDlJlaW5kZXhSZXF1ZXN0EhQKDHNvdXJjZV9pbmRleBgBIAEoCRIvCgt0YXJnZXRfc3BlYxgCIAEoCzIaLnR1cmJvLnNlYXJjaC52MS5JbmRleFNwZWMSEgoKc3dhcF9hbGlhcxgDIAEoCSJYCg9SZWluZGV4UmVzcG9uc2USLgoHc3VtbWFyeRgBIAEoCzIdLnR1cmJvLnNlYXJjaC52MS5JbmRleFN1bW1hcnkSFQoNc3dhcHBlZF9hbGlhcxgCIAEoCSI0Cg9TZXRBbGlhc1JlcXVlc3QSDQoFYWxpYXMYASABKAkSEgoKaW5kZXhfbmFtZRgCIAEoCSISChBTZXRBbGlhc1Jlc3BvbnNlIiMKEkRlbGV0ZUFsaWFzUmVxdWVzdBINCgVhbGlhcxgBIAEoCSIVChNEZWxldGVBbGlhc1Jlc3BvbnNlIi8KCkFsaWFzRW50cnkSDQoFYWxpYXMYASABKAkSEgoKaW5kZXhfbmFtZRgCIAEoCSIUChJMaXN0QWxpYXNlc1JlcXVlc3QiQwoTTGlzdEFsaWFzZXNSZXNwb25zZRIsCgdhbGlhc2VzGAEgAygLMhsudHVyYm8uc2VhcmNoLnYxLkFsaWFzRW50cnkiPgoSVGVybUZyZXF1ZW5jeUVudHJ5EgwKBHRlcm0YASABKAkSGgoSZG9jdW1lbnRfZnJlcXVlbmN5GAIgASgEImQKFFNldENvbGxlY3Rpb25SZXF1ZXN0EhcKD2NvbGxlY3Rpb25fbmFtZRgBIAEoCRIWCg5iYXNlbGluZV90ZXJtcxgCIAMoCRIbChNvb3ZfYWxlcnRfdGhyZXNob2xkGAMgASgBIkwKFVNldENvbGxlY3Rpb25SZXNwb25zZRIzCgpjb2xsZWN0aW9uGAEgASgLMh8udHVyYm8uc2VhcmNoLnYxLkNvbGxlY3Rpb25JbmZvIi8KFEdldENvbGxlY3Rpb25SZXF1ZXN0EhcKD2NvbGxlY3Rpb25fbmFtZRgBIAEoCSJMChVHZXRDb2xsZWN0aW9uUmVzcG9uc2USMwoKY29sbGVjdGlvbhgBIAEoCzIfLnR1cmJvLnNlYXJjaC52MS5Db2xsZWN0aW9uSW5mbyIYChZMaXN0Q29sbGVjdGlvbnNSZXF1ZXN0Ik8KF0xpc3RDb2xsZWN0aW9uc1Jlc3BvbnNlEjQKC2NvbGxlY3Rpb25zGAEgAygLMh8udHVyYm8uc2VhcmNoLnYxLkNvbGxlY3Rpb25JbmZvIjIKF0RlbGV0ZUNvbGxlY3Rpb25SZXF1ZXN0EhcKD2NvbGxlY3Rpb25fbmFtZRgBIAEoCSIaChhEZWxldGVDb2xsZWN0aW9uUmVzcG9uc2UiwQEKDkNvbGxlY3Rpb25JbmZvEhcKD2NvbGxlY3Rpb25fbmFtZRgBIAEoCRITCgt0b3RhbF91bml0cxgCIAEoBBITCgttZWFuX2xlbmd0aBgDIAEoARIXCg92b2NhYnVsYXJ5X3NpemUYBCABKAQSGwoTb292X2FsZXJ0X3RocmVzaG9sZBgFIAEoARI2Cgl0b3BfdGVybXMYBiADKAsyIy50dXJiby5zZWFyY2gudjEuVGVybUZyZXF1ZW5jeUVudHJ5IsABChVWb2NhYnVsYXJ5RHJpZnRSZXBvcnQSFwoPY29sbGVjdGlvbl9uYW1lGAEgASgJEhsKE3ZvY2FidWxhcnlfY292ZXJhZ2UYAiABKAESEQoJb292X3JhdGlvGAMgASgBEhEKCW5ld190ZXJtcxgEIAMoCRI2Cgl0b3BfdGVybXMYBSADKAsyIy50dXJiby5zZWFyY2gudjEuVGVybUZyZXF1ZW5jeUVudHJ5EhMKC3RvdGFsX3VuaXRzGAYgASgEIkgKFldhdGNoQ29sbGVjdGlvblJlcXVlc3QSFwoPY29sbGVjdGlvbl9uYW1lGAEgASgJEhUKDW1pbl9vb3ZfcmF0aW8YAiABKAEieAoPQ29sbGVjdGlvbkV2ZW50EhcKD2NvbGxlY3Rpb25fbmFtZRgBIAEoCRIUCgxzb3VyY2VfaW5kZXgYAiABKAkSNgoGcmVwb3J0GAMgASgLMiYudHVyYm8uc2VhcmNoLnYxLlZvY2FidWxhcnlEcmlmdFJlcG9ydCpaChFWZWN0b3JTdG9yYWdlS2luZBIgChxWRUNUT1JfU1RPUkFHRV9LSU5EX0ZMQVRfRjMyEAASIwofVkVDVE9SX1NUT1JBR0VfS0lORF9UVVJCT19RVUFOVBABKkUKDkRpc3RhbmNlTWV0cmljEhoKFkRJU1RBTkNFX01FVFJJQ19DT1NJTkUQABIXChNESVNUQU5DRV9NRVRSSUNfRE9UEAEqTQoRTm9ybWFsaXphdGlvbk1vZGUSGwoXTk9STUFMSVpBVElPTl9NT0RFX05PTkUQABIbChdOT1JNQUxJWkFUSU9OX01PREVfVU5JVBABKkEKDVRlcm1NYXRjaE1vZGUSFwoTVEVSTV9NQVRDSF9NT0RFX0FOWRAAEhcKE1RFUk1fTUFUQ0hfTU9ERV9BTEwQASo7CgxKb2luT3BlcmF0b3ISFAoQSk9JTl9PUEVSQVRPUl9PUhAAEhUKEUpPSU5fT1BFUkFUT1JfQU5EEAEqUAoORnVzaW9uU3RyYXRlZ3kSGQoVRlVTSU9OX1NUUkFURUdZX1NDT1JFEAASIwofRlVTSU9OX1NUUkFURUdZX1JFQ0lQUk9DQUxfUkFOSxABMtgMChJUdXJib1NlYXJjaFNlcnZpY2UScgoTTGlzdFNlYXJjaFByb3ZpZGVycxIrLnR1cmJvLnNlYXJjaC52MS5MaXN0U2VhcmNoUHJvdmlkZXJzUmVxdWVzdBosLnR1cmJvLnNlYXJjaC52MS5MaXN0U2VhcmNoUHJvdmlkZXJzUmVzcG9uc2UiABJaCgtMaXN0SW5kZXhlcxIjLnR1cmJvLnNlYXJjaC52MS5MaXN0SW5kZXhlc1JlcXVlc3QaJC50dXJiby5zZWFyY2gudjEuTGlzdEluZGV4ZXNSZXNwb25zZSIAEloKC0NyZWF0ZUluZGV4EiMudHVyYm8uc2VhcmNoLnYxLkNyZWF0ZUluZGV4UmVxdWVzdBokLnR1cmJvLnNlYXJjaC52MS5DcmVhdGVJbmRleFJlc3BvbnNlIgASWgoLRGVsZXRlSW5kZXgSIy50dXJiby5zZWFyY2gudjEuRGVsZXRlSW5kZXhSZXF1ZXN0GiQudHVyYm8uc2VhcmNoLnYxLkRlbGV0ZUluZGV4UmVzcG9uc2UiABJkCg5JbmRleERvY3VtZW50cxIlLnR1cmJvLnNlYXJjaC52MS5JbmRleERvY3VtZW50UmVxdWVzdBonLnR1cmJvLnNlYXJjaC52MS5JbmRleERvY3VtZW50c1Jlc3BvbnNlIgAoARJLCgZTZWFyY2gSHi50dXJiby5zZWFyY2gudjEuU2VhcmNoUmVxdWVzdBofLnR1cmJvLnNlYXJjaC52MS5TZWFyY2hSZXNwb25zZSIAEl0KDFBlcnNpc3RJbmRleBIkLnR1cmJvLnNlYXJjaC52MS5QZXJzaXN0SW5kZXhSZXF1ZXN0GiUudHVyYm8uc2VhcmNoLnYxLlBlcnNpc3RJbmRleFJlc3BvbnNlIgASVAoJU2VhbEluZGV4EiEudHVyYm8uc2VhcmNoLnYxLlNlYWxJbmRleFJlcXVlc3QaIi50dXJiby5zZWFyY2gudjEuU2VhbEluZGV4UmVzcG9uc2UiABJOCgdSZWluZGV4Eh8udHVyYm8uc2VhcmNoLnYxLlJlaW5kZXhSZXF1ZXN0GiAudHVyYm8uc2VhcmNoLnYxLlJlaW5kZXhSZXNwb25zZSIAElEKCFNldEFsaWFzEiAudHVyYm8uc2VhcmNoLnYxLlNldEFsaWFzUmVxdWVzdBohLnR1cmJvLnNlYXJjaC52MS5TZXRBbGlhc1Jlc3BvbnNlIgASWgoLRGVsZXRlQWxpYXMSIy50dXJiby5zZWFyY2gudjEuRGVsZXRlQWxpYXNSZXF1ZXN0GiQudHVyYm8uc2VhcmNoLnYxLkRlbGV0ZUFsaWFzUmVzcG9uc2UiABJaCgtMaXN0QWxpYXNlcxIjLnR1cmJvLnNlYXJjaC52MS5MaXN0QWxpYXNlc1JlcXVlc3QaJC50dXJiby5zZWFyY2gudjEuTGlzdEFsaWFzZXNSZXNwb25zZSIAEmAKDVNldENvbGxlY3Rpb24SJS50dXJiby5zZWFyY2gudjEuU2V0Q29sbGVjdGlvblJlcXVlc3QaJi50dXJiby5zZWFyY2gudjEuU2V0Q29sbGVjdGlvblJlc3BvbnNlIgASYAoNR2V0Q29sbGVjdGlvbhIlLnR1cmJvLnNlYXJjaC52MS5HZXRDb2xsZWN0aW9uUmVxdWVzdBomLnR1cmJvLnNlYXJjaC52MS5HZXRDb2xsZWN0aW9uUmVzcG9uc2UiABJmCg9MaXN0Q29sbGVjdGlvbnMSJy50dXJiby5zZWFyY2gudjEuTGlzdENvbGxlY3Rpb25zUmVxdWVzdBooLnR1cmJvLnNlYXJjaC52MS5MaXN0Q29sbGVjdGlvbnNSZXNwb25zZSIAEmkKEERlbGV0ZUNvbGxlY3Rpb24SKC50dXJiby5zZWFyY2gudjEuRGVsZXRlQ29sbGVjdGlvblJlcXVlc3QaKS50dXJiby5zZWFyY2gudjEuRGVsZXRlQ29sbGVjdGlvblJlc3BvbnNlIgASYAoPV2F0Y2hDb2xsZWN0aW9uEicudHVyYm8uc2VhcmNoLnYxLldhdGNoQ29sbGVjdGlvblJlcXVlc3QaIC50dXJiby5zZWFyY2gudjEuQ29sbGVjdGlvbkV2ZW50IgAwAWIGcHJvdG8z");
    IndexDocumentRequestSchema = /* @__PURE__ */ messageDesc(file_turbo_search, 18);
    VectorStorageKind = /* @__PURE__ */ ((VectorStorageKind2) => {
      VectorStorageKind2[VectorStorageKind2["FLAT_F32"] = 0] = "FLAT_F32";
      VectorStorageKind2[VectorStorageKind2["TURBO_QUANT"] = 1] = "TURBO_QUANT";
      return VectorStorageKind2;
    })(VectorStorageKind || {});
    DistanceMetric = /* @__PURE__ */ ((DistanceMetric2) => {
      DistanceMetric2[DistanceMetric2["COSINE"] = 0] = "COSINE";
      DistanceMetric2[DistanceMetric2["DOT"] = 1] = "DOT";
      return DistanceMetric2;
    })(DistanceMetric || {});
    TurboSearchService = /* @__PURE__ */ serviceDesc(file_turbo_search, 0);
  }
});

// demo/web/src/gen/turbo_training_pb.ts
var file_turbo_training, ListModelCatalogRequestSchema, ListModelCatalogResponseSchema, InstallStage, TrainStage, TurboCatalogService, TurboTrainingService;
var init_turbo_training_pb = __esm({
  "demo/web/src/gen/turbo_training_pb.ts"() {
    "use strict";
    init_codegenv2();
    file_turbo_training = /* @__PURE__ */ fileDesc("ChR0dXJib190cmFpbmluZy5wcm90bxIRdHVyYm8udHJhaW5pbmcudjEiXgoLTW9kZWxTb3VyY2USDAoEbmFtZRgBIAEoCRIPCgdhZGRyZXNzGAIgASgJEjAKB3NpZ25faW4YAyABKA4yHy50dXJiby50cmFpbmluZy52MS5Tb3VyY2VTaWduSW4iJwoXTGlzdE1vZGVsU291cmNlc1JlcXVlc3QSDAoEdXNlchgBIAEoCSJ/ChhMaXN0TW9kZWxTb3VyY2VzUmVzcG9uc2USDAoEdXNlchgBIAEoCRIvCgdzb3VyY2VzGAIgAygLMh4udHVyYm8udHJhaW5pbmcudjEuTW9kZWxTb3VyY2USDQoFYWRtaW4YAyABKAgSFQoNZHJpdmVfc2lnbl9pbhgEIAEoCCKGAQoaUmVnaXN0ZXJNb2RlbFNvdXJjZVJlcXVlc3QSDAoEdXNlchgBIAEoCRIMCgRuYW1lGAIgASgJEg8KB2FkZHJlc3MYAyABKAkSDwoHYXBpX2tleRgEIAEoCRIqCgdzM19rZXlzGAUgASgLMhkudHVyYm8udHJhaW5pbmcudjEuUzNLZXlzInMKBlMzS2V5cxIVCg1hY2Nlc3Nfa2V5X2lkGAEgASgJEhkKEXNlY3JldF9hY2Nlc3Nfa2V5GAIgASgJEhUKDXNlc3Npb25fdG9rZW4YAyABKAkSDgoGcmVnaW9uGAQgASgJEhAKCGVuZHBvaW50GAUgASgJIlsKG1JlZ2lzdGVyTW9kZWxTb3VyY2VSZXNwb25zZRIMCgR1c2VyGAEgASgJEi4KBnNvdXJjZRgCIAEoCzIeLnR1cmJvLnRyYWluaW5nLnYxLk1vZGVsU291cmNlIjYKGFJlbW92ZU1vZGVsU291cmNlUmVxdWVzdBIMCgR1c2VyGAEgASgJEgwKBG5hbWUYAiABKAkiQQoZUmVtb3ZlTW9kZWxTb3VyY2VSZXNwb25zZRIMCgR1c2VyGAEgASgJEhYKDndhc19yZWdpc3RlcmVkGAIgASgIIkYKF1N0YXJ0RHJpdmVTaWduSW5SZXF1ZXN0EgwKBHVzZXIYASABKAkSDAoEbmFtZRgCIAEoCRIPCgdhZGRyZXNzGAMgASgJIlQKGFN0YXJ0RHJpdmVTaWduSW5SZXNwb25zZRIVCg1hdXRob3JpemVfdXJsGAEgASgJEg0KBXN0YXRlGAIgASgJEhIKCmV4cGlyZXNfaW4YAyABKA0iRQoYRmluaXNoRHJpdmVTaWduSW5SZXF1ZXN0EgwKBHVzZXIYASABKAkSDQoFc3RhdGUYAiABKAkSDAoEY29kZRgDIAEoCSJZChlGaW5pc2hEcml2ZVNpZ25JblJlc3BvbnNlEgwKBHVzZXIYASABKAkSLgoGc291cmNlGAIgASgLMh4udHVyYm8udHJhaW5pbmcudjEuTW9kZWxTb3VyY2UiLQoMTGljZW5jZVRlcm1zEg8KB2xpY2VuY2UYASABKAkSDAoEdGV4dBgCIAEoCSJGCg5UcmFpbmluZ1NvdXJjZRIMCgRuYW1lGAEgASgJEg8KB2xpY2VuY2UYAiABKAkSFQoNbGljZW5jZV90ZXJtcxgDIAEoCSKqAQoLQ2F0YWxvZ0ZpbGUSDAoEcGF0aBgBIAEoCRILCgN1cmwYAiABKAkSDAoEc2l6ZRgDIAEoBBIOCgZzaGEyNTYYBCABKAkSDgoGc2hhNTEyGAUgASgJEhMKC2NvbXByZXNzaW9uGAYgASgJEhYKDmRvd25sb2FkX2J5dGVzGAcgASgEEhcKD2Rvd25sb2FkX3NoYTI1NhgIIAEoCRIMCgRhbHNvGAkgAygJIrgDCgxDYXRhbG9nRW50cnkSCgoCaWQYASABKAkSDAoEa2luZBgCIAEoCRIRCgljb21wb25lbnQYAyABKAkSEAoIbGFuZ3VhZ2UYBCABKAkSDgoGZm9ybWF0GAUgASgJEg8KB3ZlcnNpb24YBiABKAkSDwoHbGljZW5jZRgHIAEoCRIVCg1saWNlbmNlX3Rlcm1zGAggASgJEhUKDWxpY2VuY2VfY2xhc3MYCSABKAkSEwoLYXR0cmlidXRpb24YCiABKAkSNQoKdHJhaW5lZF9vbhgLIAMoCzIhLnR1cmJvLnRyYWluaW5nLnYxLlRyYWluaW5nU291cmNlEi0KBWZpbGVzGAwgAygLMh4udHVyYm8udHJhaW5pbmcudjEuQ2F0YWxvZ0ZpbGUSEwoLdG90YWxfYnl0ZXMYDSABKAQSLgoFdGVybXMYDiADKAsyHy50dXJiby50cmFpbmluZy52MS5MaWNlbmNlVGVybXMSNgoNbWlzc2luZ190ZXJtcxgPIAMoCzIfLnR1cmJvLnRyYWluaW5nLnYxLkxpY2VuY2VUZXJtcxIRCglpbnN0YWxsZWQYECABKAgiRwoXTGlzdE1vZGVsQ2F0YWxvZ1JlcXVlc3QSDAoEdXNlchgBIAEoCRIMCgRraW5kGAIgASgJEhAKCGxhbmd1YWdlGAMgASgJIkwKGExpc3RNb2RlbENhdGFsb2dSZXNwb25zZRIwCgdlbnRyaWVzGAEgAygLMh8udHVyYm8udHJhaW5pbmcudjEuQ2F0YWxvZ0VudHJ5Il4KDkluc3RhbGxlZE1vZGVsEgoKAmlkGAEgASgJEg8KB3ZlcnNpb24YAiABKAkSCwoDZGlyGAMgASgJEg0KBWZpbGVzGAQgAygJEhMKC3RvdGFsX2J5dGVzGAUgASgEIhwKGkxpc3RJbnN0YWxsZWRNb2RlbHNSZXF1ZXN0IlAKG0xpc3RJbnN0YWxsZWRNb2RlbHNSZXNwb25zZRIxCgZtb2RlbHMYASADKAsyIS50dXJiby50cmFpbmluZy52MS5JbnN0YWxsZWRNb2RlbCJ4Ch5SZWNvcmRMaWNlbmNlQWNjZXB0YW5jZVJlcXVlc3QSDAoEdXNlchgBIAEoCRIPCgdsaWNlbmNlGAIgASgJEg0KBXRlcm1zGAMgASgJEhMKC2FydGlmYWN0X2lkGAQgASgJEhMKC3RleHRfc2hhMjU2GAUgASgJIncKH1JlY29yZExpY2VuY2VBY2NlcHRhbmNlUmVzcG9uc2USDAoEdXNlchgBIAEoCRIxCghhY2NlcHRlZBgCIAEoCzIfLnR1cmJvLnRyYWluaW5nLnYxLkxpY2VuY2VUZXJtcxITCgthY2NlcHRlZF9hdBgDIAEoBCJOCh5SZXZva2VMaWNlbmNlQWNjZXB0YW5jZVJlcXVlc3QSDAoEdXNlchgBIAEoCRIPCgdsaWNlbmNlGAIgASgJEg0KBXRlcm1zGAMgASgJIncKH1Jldm9rZUxpY2VuY2VBY2NlcHRhbmNlUmVzcG9uc2USDAoEdXNlchgBIAEoCRIwCgdyZXZva2VkGAIgASgLMh8udHVyYm8udHJhaW5pbmcudjEuTGljZW5jZVRlcm1zEhQKDHdhc19hY2NlcHRlZBgDIAEoCCKCAQoRTGljZW5jZUFjY2VwdGFuY2USLgoFdGVybXMYASABKAsyHy50dXJiby50cmFpbmluZy52MS5MaWNlbmNlVGVybXMSEwoLYWNjZXB0ZWRfYXQYAiABKAQSEwoLYXJ0aWZhY3RfaWQYAyABKAkSEwoLdGV4dF9zaGEyNTYYBCABKAkiLQodTGlzdExpY2VuY2VBY2NlcHRhbmNlc1JlcXVlc3QSDAoEdXNlchgBIAEoCSJ1Ch5MaXN0TGljZW5jZUFjY2VwdGFuY2VzUmVzcG9uc2USDAoEdXNlchgBIAEoCRI2CghhY2NlcHRlZBgCIAMoCzIkLnR1cmJvLnRyYWluaW5nLnYxLkxpY2VuY2VBY2NlcHRhbmNlEg0KBWFkbWluGAMgASgIIjgKE0luc3RhbGxNb2RlbFJlcXVlc3QSDAoEdXNlchgBIAEoCRITCgthcnRpZmFjdF9pZBgCIAEoCSKGAQoPSW5zdGFsbFByb2dyZXNzEi4KBXN0YWdlGAEgASgOMh8udHVyYm8udHJhaW5pbmcudjEuSW5zdGFsbFN0YWdlEhIKCmZpbGVfaW5kZXgYAiABKA0SEgoKZmlsZV9jb3VudBgDIAEoDRIMCgRwYXRoGAQgASgJEg0KBWJ5dGVzGAUgASgEIo4BChJJbnN0YWxsTW9kZWxVcGRhdGUSNgoIcHJvZ3Jlc3MYASABKAsyIi50dXJiby50cmFpbmluZy52MS5JbnN0YWxsUHJvZ3Jlc3NIABI2CglpbnN0YWxsZWQYAiABKAsyIS50dXJiby50cmFpbmluZy52MS5JbnN0YWxsZWRNb2RlbEgAQggKBnVwZGF0ZSI5ChREZXNjcmliZU1vZGVsUmVxdWVzdBIMCgR1c2VyGAEgASgJEhMKC2FydGlmYWN0X2lkGAIgASgJIkcKFURlc2NyaWJlTW9kZWxSZXNwb25zZRIuCgVlbnRyeRgBIAEoCzIfLnR1cmJvLnRyYWluaW5nLnYxLkNhdGFsb2dFbnRyeSJIChNSZXNvbHZlTW9kZWxSZXF1ZXN0Eg4KBnNoYTI1NhgBIAEoCRITCgthcnRpZmFjdF9pZBgCIAEoCRIMCgR1c2VyGAMgASgJIlQKFFJlc29sdmVNb2RlbFJlc3BvbnNlEi4KBWVudHJ5GAEgASgLMh8udHVyYm8udHJhaW5pbmcudjEuQ2F0YWxvZ0VudHJ5EgwKBHBhdGgYAiABKAkiVwoUUmVhZE1vZGVsRmlsZVJlcXVlc3QSDAoEdXNlchgBIAEoCRITCgthcnRpZmFjdF9pZBgCIAEoCRIMCgRwYXRoGAMgASgJEg4KBnNoYTI1NhgEIAEoCSJZCg5Nb2RlbEZpbGVDaHVuaxIuCgRmaWxlGAEgASgLMh4udHVyYm8udHJhaW5pbmcudjEuQ2F0YWxvZ0ZpbGVIABIOCgRkYXRhGAIgASgMSABCBwoFZnJhbWUieAoHVGVhY2hlchIMCgRuYW1lGAEgASgJEhAKCG1vZGVsX2lkGAIgASgJEhAKCHJldmlzaW9uGAMgASgJEhcKD21hbmlmZXN0X3NoYTI1NhgEIAEoCRIOCgZoaWRkZW4YBSABKA0SEgoKdm9jYWJfc2l6ZRgGIAEoDSIVChNMaXN0VGVhY2hlcnNSZXF1ZXN0IkQKFExpc3RUZWFjaGVyc1Jlc3BvbnNlEiwKCHRlYWNoZXJzGAEgAygLMhoudHVyYm8udHJhaW5pbmcudjEuVGVhY2hlciL5AQoXVHJhaW5TdGF0aWNNb2RlbFJlcXVlc3QSDAoEbmFtZRgBIAEoCRIPCgd0ZWFjaGVyGAIgASgJEhAKCHBjYV9kaW1zGAMgASgNEhcKD3NpZl9jb2VmZmljaWVudBgEIAEoARItCgVkdHlwZRgFIAEoDjIeLnR1cmJvLnRyYWluaW5nLnYxLlN0YXRpY0R0eXBlEhIKCm1heF9sZW5ndGgYBiABKA0SHgoWdm9jYWJ1bGFyeV9hcnRpZmFjdF9pZBgHIAEoCRINCgV0ZXJtcxgIIAMoCRIQCghyZXZpc2lvbhgJIAEoCRIQCghzZXNzaW9ucxgKIAEoDSL2AQoYVHJhaW5TdGF0aWNNb2RlbFByb2dyZXNzEiwKBXN0YWdlGAEgASgOMh0udHVyYm8udHJhaW5pbmcudjEuVHJhaW5TdGFnZRIXCg9jb21wbGV0ZWRfaXRlbXMYAiABKAQSEwoLdG90YWxfaXRlbXMYAyABKAQSEwoLYWRkZWRfdGVybXMYBCABKAQSFQoNcmVmdXNlZF90ZXJtcxgFIAEoBBIaChJleHBsYWluZWRfdmFyaWFuY2UYBiABKAESNgoHcXVhbGl0eRgHIAEoCzIlLnR1cmJvLnRyYWluaW5nLnYxLlN0YXRpY01vZGVsUXVhbGl0eSJQChFUZWFjaGVyUHJvdmVuYW5jZRIQCghtb2RlbF9pZBgBIAEoCRIQCghyZXZpc2lvbhgCIAEoCRIXCg9tYW5pZmVzdF9zaGEyNTYYAyABKAkiWQoSU3RhdGljTW9kZWxRdWFsaXR5EhEKCWJhc2VfdG9wMRgBIAEoARITCgtzdGF0aWNfdG9wMRgCIAEoARIbChNzaW1pbGFyaXR5X3NwZWFybWFuGAMgASgBIjoKDEFydGlmYWN0RmlsZRIMCgRwYXRoGAEgASgJEgwKBHNpemUYAiABKAQSDgoGc2hhMjU2GAMgASgJIvwCChVTdGF0aWNNb2RlbERlc2NyaXB0b3ISDAoEbmFtZRgBIAEoCRIQCghtb2RlbF9pZBgCIAEoCRIQCghyZXZpc2lvbhgDIAEoCRIXCg9tYW5pZmVzdF9zaGEyNTYYBCABKAkSDAoEZGltcxgFIAEoDRISCgp2b2NhYl9zaXplGAYgASgNEhUKDWxlYXJuZWRfdGVybXMYByABKA0SDQoFZHR5cGUYCCABKAkSNQoHdGVhY2hlchgJIAEoCzIkLnR1cmJvLnRyYWluaW5nLnYxLlRlYWNoZXJQcm92ZW5hbmNlEjYKB3F1YWxpdHkYCiABKAsyJS50dXJiby50cmFpbmluZy52MS5TdGF0aWNNb2RlbFF1YWxpdHkSLgoFZmlsZXMYCyADKAsyHy50dXJiby50cmFpbmluZy52MS5BcnRpZmFjdEZpbGUSEAoIdmVyaWZpZWQYDCABKAgSDwoHcHJvYmxlbRgNIAEoCRIOCgZzZXJ2ZWQYDiABKAgiKwoLUmVmdXNlZFRlcm0SDAoEdGVybRgBIAEoCRIOCgZyZWFzb24YAiABKAki1AEKElRyYWluZWRTdGF0aWNNb2RlbBI3CgVtb2RlbBgBIAEoCzIoLnR1cmJvLnRyYWluaW5nLnYxLlN0YXRpY01vZGVsRGVzY3JpcHRvchITCgthZGRlZF90ZXJtcxgCIAMoCRI1Cg1yZWZ1c2VkX3Rlcm1zGAMgAygLMh4udHVyYm8udHJhaW5pbmcudjEuUmVmdXNlZFRlcm0SHgoWdm9jYWJ1bGFyeV9hcnRpZmFjdF9pZBgEIAEoCRIZChF2b2NhYnVsYXJ5X3NoYTI1NhgFIAEoCSKdAQoWVHJhaW5TdGF0aWNNb2RlbFVwZGF0ZRI/Cghwcm9ncmVzcxgBIAEoCzIrLnR1cmJvLnRyYWluaW5nLnYxLlRyYWluU3RhdGljTW9kZWxQcm9ncmVzc0gAEjgKB3RyYWluZWQYAiABKAsyJS50dXJiby50cmFpbmluZy52MS5UcmFpbmVkU3RhdGljTW9kZWxIAEIICgZ1cGRhdGUiGQoXTGlzdFN0YXRpY01vZGVsc1JlcXVlc3QiVAoYTGlzdFN0YXRpY01vZGVsc1Jlc3BvbnNlEjgKBm1vZGVscxgBIAMoCzIoLnR1cmJvLnRyYWluaW5nLnYxLlN0YXRpY01vZGVsRGVzY3JpcHRvciIoChhEZWxldGVTdGF0aWNNb2RlbFJlcXVlc3QSDAoEbmFtZRgBIAEoCSItChlEZWxldGVTdGF0aWNNb2RlbFJlc3BvbnNlEhAKCHVubG9hZGVkGAEgASgIIu4BChNUcmFpbkNvbXBvbmVudFN0YXJ0EjMKCWNvbXBvbmVudBgBIAEoDjIgLnR1cmJvLnRyYWluaW5nLnYxLkNvbXBvbmVudEtpbmQSEAoIbGFuZ3VhZ2UYAiABKAkSSgoKcGFyYW1ldGVycxgDIAMoCzI2LnR1cmJvLnRyYWluaW5nLnYxLlRyYWluQ29tcG9uZW50U3RhcnQuUGFyYW1ldGVyc0VudHJ5EhEKCW5hbWVfdHlwZRgEIAEoCRoxCg9QYXJhbWV0ZXJzRW50cnkSCwoDa2V5GAEgASgJEg0KBXZhbHVlGAIgASgJOgI4ASJrChVUcmFpbkNvbXBvbmVudFJlcXVlc3QSNwoFc3RhcnQYASABKAsyJi50dXJiby50cmFpbmluZy52MS5UcmFpbkNvbXBvbmVudFN0YXJ0SAASEQoHc2FtcGxlcxgCIAEoDEgAQgYKBHBhcnQirwEKFlRyYWluQ29tcG9uZW50UHJvZ3Jlc3MSMAoFc3RhZ2UYASABKA4yIS50dXJiby50cmFpbmluZy52MS5Db21wb25lbnRTdGFnZRIPCgdzYW1wbGVzGAIgASgEEhEKCWl0ZXJhdGlvbhgDIAEoDRIPCgdjb3JyZWN0GAQgASgEEg4KBmV2ZW50cxgFIAEoBBIPCgdtZWFzdXJlGAYgASgJEg0KBXZhbHVlGAcgASgBInYKEFRyYWluZWRDb21wb25lbnQSMwoJY29tcG9uZW50GAEgASgOMiAudHVyYm8udHJhaW5pbmcudjEuQ29tcG9uZW50S2luZBIPCgdzYW1wbGVzGAIgASgEEgwKBHNpemUYAyABKAQSDgoGc2hhMjU2GAQgASgJIqgBChRUcmFpbkNvbXBvbmVudFVwZGF0ZRI9Cghwcm9ncmVzcxgBIAEoCzIpLnR1cmJvLnRyYWluaW5nLnYxLlRyYWluQ29tcG9uZW50UHJvZ3Jlc3NIABIPCgVtb2RlbBgCIAEoDEgAEjYKB3RyYWluZWQYAyABKAsyIy50dXJiby50cmFpbmluZy52MS5UcmFpbmVkQ29tcG9uZW50SABCCAoGdXBkYXRlIqgBChhTdHJlYW1pbmdUcmFpbmluZ1JlcXVlc3QSOgoFc3RhcnQYASABKAsyKS50dXJiby50cmFpbmluZy52MS5TdHJlYW1pbmdUcmFpbmluZ1N0YXJ0SAASNQoIZG9jdW1lbnQYAiABKAsyIS50dXJiby50cmFpbmluZy52MS5Db3JwdXNEb2N1bWVudEgAEhEKB3NhbXBsZXMYAyABKAxIAEIGCgRwYXJ0IpUBChZTdHJlYW1pbmdUcmFpbmluZ1N0YXJ0EjMKBmNvcnB1cxgBIAEoCzIhLnR1cmJvLnRyYWluaW5nLnYxLkNvcnB1c1RyYWluaW5nSAASPwoJY29tcG9uZW50GAIgASgLMioudHVyYm8udHJhaW5pbmcudjEuTmV1cmFsQ29tcG9uZW50VHJhaW5pbmdIAEIFCgNqb2IiLgoOQ29ycHVzRG9jdW1lbnQSDgoGZG9jX2lkGAEgASgJEgwKBHRleHQYAiABKAkiswEKDkNvcnB1c1RyYWluaW5nEjcKCnZvY2FidWxhcnkYASABKAsyIy50dXJiby50cmFpbmluZy52MS5Db3JwdXNWb2NhYnVsYXJ5EjkKBW1vZGVsGAIgASgLMioudHVyYm8udHJhaW5pbmcudjEuVHJhaW5TdGF0aWNNb2RlbFJlcXVlc3QSLQoFaW5kZXgYAyABKAsyHi50dXJiby50cmFpbmluZy52MS5Db3JwdXNJbmRleCL5AQoQQ29ycHVzVm9jYWJ1bGFyeRIaChJtaW5fdGVybV9mcmVxdWVuY3kYASABKA0SEQoJbWF4X3Rlcm1zGAIgASgNEhEKCWxvd2VyY2FzZRgDIAEoCBIYChBmaWx0ZXJfc3RvcHdvcmRzGAQgASgIEhYKDmluY2x1ZGVfbmdyYW1zGAUgASgIEhYKDm1pbl9uZ3JhbV9zaXplGAYgASgNEhYKDm1heF9uZ3JhbV9zaXplGAcgASgNEg8KB21pbl9wbWkYCCABKAESHgoWZGljdGlvbmFyeV9hcnRpZmFjdF9pZBgJIAEoCRIQCghsYW5ndWFnZRgKIAEoCSK8AQoLQ29ycHVzSW5kZXgSEgoKaW5kZXhfbmFtZRgBIAEoCRI2CgdzdG9yYWdlGAIgASgOMiUudHVyYm8udHJhaW5pbmcudjEuQ29ycHVzSW5kZXhTdG9yYWdlEhIKCnF1YW50X2JpdHMYAyABKA0SFwoPcXVhbnRfY2FsaWJyYXRlGAQgASgIEhcKD2NvbGxlY3Rpb25fbmFtZRgFIAEoCRIbChNjaHVua19idWRnZXRfdG9rZW5zGAYgASgNIuYDChdOZXVyYWxDb21wb25lbnRUcmFpbmluZxI5Cgljb21wb25lbnQYASABKA4yJi50dXJiby50cmFpbmluZy52MS5OZXVyYWxDb21wb25lbnRLaW5kEi8KBnRhZ3NldBgCIAEoDjIfLnR1cmJvLnRyYWluaW5nLnYxLkNvbmxsdVRhZ3NldBIWCg5lbWJlZGRpbmdfc2l6ZRgDIAEoDRITCgtoaWRkZW5fc2l6ZRgEIAEoDRIOCgZlcG9jaHMYBSABKA0SEgoKYmF0Y2hfc2l6ZRgGIAEoDRIVCg1sZWFybmluZ19yYXRlGAcgASgBEg8KAmwyGAggASgBSACIAQESFAoHZHJvcG91dBgJIAEoAUgBiAEBEhgKC3dvcmRfY3V0b2ZmGAogASgNSAKIAQESEQoEc2VlZBgLIAEoA0gDiAEBEjoKBmxheW91dBgMIAEoDjIqLnR1cmJvLnRyYWluaW5nLnYxLkRlcGVuZGVuY3lGZWF0dXJlTGF5b3V0EjsKCmFjdGl2YXRpb24YDSABKA4yJy50dXJiby50cmFpbmluZy52MS5EZXBlbmRlbmN5QWN0aXZhdGlvbkIFCgNfbDJCCgoIX2Ryb3BvdXRCDgoMX3dvcmRfY3V0b2ZmQgcKBV9zZWVkIswBChlTdHJlYW1pbmdUcmFpbmluZ1Byb2dyZXNzEjAKBXN0YWdlGAEgASgOMiEudHVyYm8udHJhaW5pbmcudjEuU3RyZWFtaW5nU3RhZ2USFwoPY29tcGxldGVkX2l0ZW1zGAIgASgEEhMKC3RvdGFsX2l0ZW1zGAMgASgEEkEKDGRpc3RpbGxhdGlvbhgEIAEoCzIrLnR1cmJvLnRyYWluaW5nLnYxLlRyYWluU3RhdGljTW9kZWxQcm9ncmVzcxIMCgRsb3NzGAUgASgBIpgCCg1Db3JwdXNUcmFpbmVkEh4KFnZvY2FidWxhcnlfYXJ0aWZhY3RfaWQYASABKAkSGQoRdm9jYWJ1bGFyeV9zaGEyNTYYAiABKAkSGgoSdm9jYWJ1bGFyeV9jcmVhdGVkGAMgASgIEhgKEHZvY2FidWxhcnlfdGVybXMYBCABKAQSGQoRdm9jYWJ1bGFyeV9uZ3JhbXMYBSABKAQSNAoFbW9kZWwYBiABKAsyJS50dXJiby50cmFpbmluZy52MS5UcmFpbmVkU3RhdGljTW9kZWwSEgoKaW5kZXhfbmFtZRgHIAEoCRIZChFpbmRleGVkX2RvY3VtZW50cxgIIAEoBBIWCg5pbmRleGVkX2NodW5rcxgJIAEoBCKCAQoWVHJhaW5lZE5ldXJhbENvbXBvbmVudBI5Cgljb21wb25lbnQYASABKA4yJi50dXJiby50cmFpbmluZy52MS5OZXVyYWxDb21wb25lbnRLaW5kEg8KB3NhbXBsZXMYAiABKAQSDAoEc2l6ZRgDIAEoBBIOCgZzaGEyNTYYBCABKAki6gEKF1N0cmVhbWluZ1RyYWluaW5nVXBkYXRlEkAKCHByb2dyZXNzGAEgASgLMiwudHVyYm8udHJhaW5pbmcudjEuU3RyZWFtaW5nVHJhaW5pbmdQcm9ncmVzc0gAEg8KBW1vZGVsGAIgASgMSAASMgoGY29ycHVzGAMgASgLMiAudHVyYm8udHJhaW5pbmcudjEuQ29ycHVzVHJhaW5lZEgAEj4KCWNvbXBvbmVudBgEIAEoCzIpLnR1cmJvLnRyYWluaW5nLnYxLlRyYWluZWROZXVyYWxDb21wb25lbnRIAEIICgZ1cGRhdGUqoQEKDFNvdXJjZVNpZ25JbhIeChpTT1VSQ0VfU0lHTl9JTl9VTlNQRUNJRklFRBAAEh4KGlNPVVJDRV9TSUdOX0lOX0VOVklST05NRU5UEAESGQoVU09VUkNFX1NJR05fSU5fR09PR0xFEAISGgoWU09VUkNFX1NJR05fSU5fQVBJX0tFWRADEhoKFlNPVVJDRV9TSUdOX0lOX1MzX0tFWVMQBCqiAQoMSW5zdGFsbFN0YWdlEh0KGUlOU1RBTExfU1RBR0VfVU5TUEVDSUZJRUQQABIaChZJTlNUQUxMX1NUQUdFX0FETUlUVEVEEAESHQoZSU5TVEFMTF9TVEFHRV9ET1dOTE9BRElORxACEhwKGElOU1RBTExfU1RBR0VfRE9XTkxPQURFRBADEhoKFklOU1RBTExfU1RBR0VfVkVSSUZJRUQQBCpXCgtTdGF0aWNEdHlwZRIcChhTVEFUSUNfRFRZUEVfVU5TUEVDSUZJRUQQABIUChBTVEFUSUNfRFRZUEVfRjMyEAESFAoQU1RBVElDX0RUWVBFX0YxNhACKtcBCgpUcmFpblN0YWdlEhsKF1RSQUlOX1NUQUdFX1VOU1BFQ0lGSUVEEAASGAoUVFJBSU5fU1RBR0VfQURNSVRURUQQARIUChBUUkFJTl9TVEFHRV9LRVBUEAISGQoVVFJBSU5fU1RBR0VfRU1CRURESU5HEAMSFwoTVFJBSU5fU1RBR0VfUkVEVUNFRBAEEhgKFFRSQUlOX1NUQUdFX01FQVNVUkVEEAUSFgoSVFJBSU5fU1RBR0VfU0VBTEVEEAYSFgoSVFJBSU5fU1RBR0VfTE9BREVEEAcqvAIKDUNvbXBvbmVudEtpbmQSHgoaQ09NUE9ORU5UX0tJTkRfVU5TUEVDSUZJRUQQABIkCiBDT01QT05FTlRfS0lORF9TRU5URU5DRV9ERVRFQ1RPUhABEhwKGENPTVBPTkVOVF9LSU5EX1RPS0VOSVpFUhACEh0KGUNPTVBPTkVOVF9LSU5EX1BPU19UQUdHRVIQAxIdChlDT01QT05FTlRfS0lORF9MRU1NQVRJWkVSEAQSGgoWQ09NUE9ORU5UX0tJTkRfQ0hVTktFUhAFEh4KGkNPTVBPTkVOVF9LSU5EX05BTUVfRklOREVSEAYSJwojQ09NUE9ORU5UX0tJTkRfRE9DVU1FTlRfQ0FURUdPUklaRVIQBxIkCiBDT01QT05FTlRfS0lORF9MQU5HVUFHRV9ERVRFQ1RPUhAIKqYBCg5Db21wb25lbnRTdGFnZRIfChtDT01QT05FTlRfU1RBR0VfVU5TUEVDSUZJRUQQABIcChhDT01QT05FTlRfU1RBR0VfQURNSVRURUQQARIYChRDT01QT05FTlRfU1RBR0VfUkVBRBACEh0KGUNPTVBPTkVOVF9TVEFHRV9JVEVSQVRJT04QAxIcChhDT01QT05FTlRfU1RBR0VfUEFDS0FHRUQQBCpdChJDb3JwdXNJbmRleFN0b3JhZ2USIQodQ09SUFVTX0lOREVYX1NUT1JBR0VfRkxBVF9GMzIQABIkCiBDT1JQVVNfSU5ERVhfU1RPUkFHRV9UVVJCT19RVUFOVBABKmkKE05ldXJhbENvbXBvbmVudEtpbmQSJQohTkVVUkFMX0NPTVBPTkVOVF9LSU5EX1VOU1BFQ0lGSUVEEAASKwonTkVVUkFMX0NPTVBPTkVOVF9LSU5EX0RFUEVOREVOQ1lfUEFSU0VSEAEqPgoMQ29ubGx1VGFnc2V0EhYKEkNPTkxMVV9UQUdTRVRfVVBPUxAAEhYKEkNPTkxMVV9UQUdTRVRfWFBPUxABKnIKF0RlcGVuZGVuY3lGZWF0dXJlTGF5b3V0Ei0KKURFUEVOREVOQ1lfRkVBVFVSRV9MQVlPVVRfQ0hFTl9NQU5OSU5HXzE4EAASKAokREVQRU5ERU5DWV9GRUFUVVJFX0xBWU9VVF9DT01QQUNUXzE0EAEqVgoURGVwZW5kZW5jeUFjdGl2YXRpb24SHgoaREVQRU5ERU5DWV9BQ1RJVkFUSU9OX0NVQkUQABIeChpERVBFTkRFTkNZX0FDVElWQVRJT05fUkVMVRABKs0CCg5TdHJlYW1pbmdTdGFnZRIfChtTVFJFQU1JTkdfU1RBR0VfVU5TUEVDSUZJRUQQABIcChhTVFJFQU1JTkdfU1RBR0VfQURNSVRURUQQARIdChlTVFJFQU1JTkdfU1RBR0VfQU5BTFlaSU5HEAISJwojU1RSRUFNSU5HX1NUQUdFX0xFQVJOSU5HX1ZPQ0FCVUxBUlkQAxIkCiBTVFJFQU1JTkdfU1RBR0VfRElTVElMTElOR19NT0RFTBAEEhwKGFNUUkVBTUlOR19TVEFHRV9JTkRFWElORxAFEh0KGVNUUkVBTUlOR19TVEFHRV9DT01QTEVURUQQBhIYChRTVFJFQU1JTkdfU1RBR0VfUkVBRBAHEhkKFVNUUkVBTUlOR19TVEFHRV9FUE9DSBAIEhwKGFNUUkVBTUlOR19TVEFHRV9QQUNLQUdFRBAJMrIMChNUdXJib0NhdGFsb2dTZXJ2aWNlEmsKEExpc3RNb2RlbENhdGFsb2cSKi50dXJiby50cmFpbmluZy52MS5MaXN0TW9kZWxDYXRhbG9nUmVxdWVzdBorLnR1cmJvLnRyYWluaW5nLnYxLkxpc3RNb2RlbENhdGFsb2dSZXNwb25zZRJ0ChNMaXN0SW5zdGFsbGVkTW9kZWxzEi0udHVyYm8udHJhaW5pbmcudjEuTGlzdEluc3RhbGxlZE1vZGVsc1JlcXVlc3QaLi50dXJiby50cmFpbmluZy52MS5MaXN0SW5zdGFsbGVkTW9kZWxzUmVzcG9uc2USgAEKF1JlY29yZExpY2VuY2VBY2NlcHRhbmNlEjEudHVyYm8udHJhaW5pbmcudjEuUmVjb3JkTGljZW5jZUFjY2VwdGFuY2VSZXF1ZXN0GjIudHVyYm8udHJhaW5pbmcudjEuUmVjb3JkTGljZW5jZUFjY2VwdGFuY2VSZXNwb25zZRJfCgxJbnN0YWxsTW9kZWwSJi50dXJiby50cmFpbmluZy52MS5JbnN0YWxsTW9kZWxSZXF1ZXN0GiUudHVyYm8udHJhaW5pbmcudjEuSW5zdGFsbE1vZGVsVXBkYXRlMAESYgoNRGVzY3JpYmVNb2RlbBInLnR1cmJvLnRyYWluaW5nLnYxLkRlc2NyaWJlTW9kZWxSZXF1ZXN0GigudHVyYm8udHJhaW5pbmcudjEuRGVzY3JpYmVNb2RlbFJlc3BvbnNlEl8KDFJlc29sdmVNb2RlbBImLnR1cmJvLnRyYWluaW5nLnYxLlJlc29sdmVNb2RlbFJlcXVlc3QaJy50dXJiby50cmFpbmluZy52MS5SZXNvbHZlTW9kZWxSZXNwb25zZRJdCg1SZWFkTW9kZWxGaWxlEicudHVyYm8udHJhaW5pbmcudjEuUmVhZE1vZGVsRmlsZVJlcXVlc3QaIS50dXJiby50cmFpbmluZy52MS5Nb2RlbEZpbGVDaHVuazABEoABChdSZXZva2VMaWNlbmNlQWNjZXB0YW5jZRIxLnR1cmJvLnRyYWluaW5nLnYxLlJldm9rZUxpY2VuY2VBY2NlcHRhbmNlUmVxdWVzdBoyLnR1cmJvLnRyYWluaW5nLnYxLlJldm9rZUxpY2VuY2VBY2NlcHRhbmNlUmVzcG9uc2USfQoWTGlzdExpY2VuY2VBY2NlcHRhbmNlcxIwLnR1cmJvLnRyYWluaW5nLnYxLkxpc3RMaWNlbmNlQWNjZXB0YW5jZXNSZXF1ZXN0GjEudHVyYm8udHJhaW5pbmcudjEuTGlzdExpY2VuY2VBY2NlcHRhbmNlc1Jlc3BvbnNlEmsKEExpc3RNb2RlbFNvdXJjZXMSKi50dXJiby50cmFpbmluZy52MS5MaXN0TW9kZWxTb3VyY2VzUmVxdWVzdBorLnR1cmJvLnRyYWluaW5nLnYxLkxpc3RNb2RlbFNvdXJjZXNSZXNwb25zZRJ0ChNSZWdpc3Rlck1vZGVsU291cmNlEi0udHVyYm8udHJhaW5pbmcudjEuUmVnaXN0ZXJNb2RlbFNvdXJjZVJlcXVlc3QaLi50dXJiby50cmFpbmluZy52MS5SZWdpc3Rlck1vZGVsU291cmNlUmVzcG9uc2USbgoRUmVtb3ZlTW9kZWxTb3VyY2USKy50dXJiby50cmFpbmluZy52MS5SZW1vdmVNb2RlbFNvdXJjZVJlcXVlc3QaLC50dXJiby50cmFpbmluZy52MS5SZW1vdmVNb2RlbFNvdXJjZVJlc3BvbnNlEmsKEFN0YXJ0RHJpdmVTaWduSW4SKi50dXJiby50cmFpbmluZy52MS5TdGFydERyaXZlU2lnbkluUmVxdWVzdBorLnR1cmJvLnRyYWluaW5nLnYxLlN0YXJ0RHJpdmVTaWduSW5SZXNwb25zZRJuChFGaW5pc2hEcml2ZVNpZ25JbhIrLnR1cmJvLnRyYWluaW5nLnYxLkZpbmlzaERyaXZlU2lnbkluUmVxdWVzdBosLnR1cmJvLnRyYWluaW5nLnYxLkZpbmlzaERyaXZlU2lnbkluUmVzcG9uc2UynAUKFFR1cmJvVHJhaW5pbmdTZXJ2aWNlEl8KDExpc3RUZWFjaGVycxImLnR1cmJvLnRyYWluaW5nLnYxLkxpc3RUZWFjaGVyc1JlcXVlc3QaJy50dXJiby50cmFpbmluZy52MS5MaXN0VGVhY2hlcnNSZXNwb25zZRJrChBUcmFpblN0YXRpY01vZGVsEioudHVyYm8udHJhaW5pbmcudjEuVHJhaW5TdGF0aWNNb2RlbFJlcXVlc3QaKS50dXJiby50cmFpbmluZy52MS5UcmFpblN0YXRpY01vZGVsVXBkYXRlMAESawoQTGlzdFN0YXRpY01vZGVscxIqLnR1cmJvLnRyYWluaW5nLnYxLkxpc3RTdGF0aWNNb2RlbHNSZXF1ZXN0GisudHVyYm8udHJhaW5pbmcudjEuTGlzdFN0YXRpY01vZGVsc1Jlc3BvbnNlEm4KEURlbGV0ZVN0YXRpY01vZGVsEisudHVyYm8udHJhaW5pbmcudjEuRGVsZXRlU3RhdGljTW9kZWxSZXF1ZXN0GiwudHVyYm8udHJhaW5pbmcudjEuRGVsZXRlU3RhdGljTW9kZWxSZXNwb25zZRJnCg5UcmFpbkNvbXBvbmVudBIoLnR1cmJvLnRyYWluaW5nLnYxLlRyYWluQ29tcG9uZW50UmVxdWVzdBonLnR1cmJvLnRyYWluaW5nLnYxLlRyYWluQ29tcG9uZW50VXBkYXRlKAEwARJwChFTdHJlYW1pbmdUcmFpbmluZxIrLnR1cmJvLnRyYWluaW5nLnYxLlN0cmVhbWluZ1RyYWluaW5nUmVxdWVzdBoqLnR1cmJvLnRyYWluaW5nLnYxLlN0cmVhbWluZ1RyYWluaW5nVXBkYXRlKAEwAWIGcHJvdG8z");
    ListModelCatalogRequestSchema = /* @__PURE__ */ messageDesc(file_turbo_training, 16);
    ListModelCatalogResponseSchema = /* @__PURE__ */ messageDesc(file_turbo_training, 17);
    InstallStage = /* @__PURE__ */ ((InstallStage2) => {
      InstallStage2[InstallStage2["UNSPECIFIED"] = 0] = "UNSPECIFIED";
      InstallStage2[InstallStage2["ADMITTED"] = 1] = "ADMITTED";
      InstallStage2[InstallStage2["DOWNLOADING"] = 2] = "DOWNLOADING";
      InstallStage2[InstallStage2["DOWNLOADED"] = 3] = "DOWNLOADED";
      InstallStage2[InstallStage2["VERIFIED"] = 4] = "VERIFIED";
      return InstallStage2;
    })(InstallStage || {});
    TrainStage = /* @__PURE__ */ ((TrainStage2) => {
      TrainStage2[TrainStage2["UNSPECIFIED"] = 0] = "UNSPECIFIED";
      TrainStage2[TrainStage2["ADMITTED"] = 1] = "ADMITTED";
      TrainStage2[TrainStage2["KEPT"] = 2] = "KEPT";
      TrainStage2[TrainStage2["EMBEDDING"] = 3] = "EMBEDDING";
      TrainStage2[TrainStage2["REDUCED"] = 4] = "REDUCED";
      TrainStage2[TrainStage2["MEASURED"] = 5] = "MEASURED";
      TrainStage2[TrainStage2["SEALED"] = 6] = "SEALED";
      TrainStage2[TrainStage2["LOADED"] = 7] = "LOADED";
      return TrainStage2;
    })(TrainStage || {});
    TurboCatalogService = /* @__PURE__ */ serviceDesc(file_turbo_training, 0);
    TurboTrainingService = /* @__PURE__ */ serviceDesc(file_turbo_training, 1);
  }
});

// demo/web/src/gen/turbo_vocabulary_pb.ts
var file_turbo_vocabulary, ImportDictionaryHeaderSchema, LearnVocabularyHeaderSchema, LearnVocabularyDocumentSchema, TurboVocabularyService;
var init_turbo_vocabulary_pb = __esm({
  "demo/web/src/gen/turbo_vocabulary_pb.ts"() {
    "use strict";
    init_codegenv2();
    file_turbo_vocabulary = /* @__PURE__ */ fileDesc("ChZ0dXJib192b2NhYnVsYXJ5LnByb3RvEhN0dXJiby52b2NhYnVsYXJ5LnYxIh4KHExpc3REaWN0aW9uYXJ5Rm9ybWF0c1JlcXVlc3QiZgoQRGljdGlvbmFyeUZvcm1hdBIRCglmb3JtYXRfaWQYASABKAkSEwoLZGVzY3JpcHRpb24YAiABKAkSEgoKaW1wb3J0YWJsZRgDIAEoCBIWCg5uZWVkc19sYW5ndWFnZRgEIAEoCCKfAQoLU3RvcmVMaW1pdHMSDQoFc3RvcmUYASABKAgSDQoFYWRtaW4YAiABKAgSIwobbWF4X2RpY3Rpb25hcnlfdXBsb2FkX2J5dGVzGAMgASgEEhcKD21heF9sZWFybl9ieXRlcxgEIAEoBBIWCg5tYXhfbmdyYW1fc2l6ZRgFIAEoDRIcChRkb3dubG9hZF9jaHVua19ieXRlcxgGIAEoDSKJAQodTGlzdERpY3Rpb25hcnlGb3JtYXRzUmVzcG9uc2USNgoHZm9ybWF0cxgBIAMoCzIlLnR1cmJvLnZvY2FidWxhcnkudjEuRGljdGlvbmFyeUZvcm1hdBIwCgZsaW1pdHMYAiABKAsyIC50dXJiby52b2NhYnVsYXJ5LnYxLlN0b3JlTGltaXRzIp4BChxEaWN0aW9uYXJ5QXJ0aWZhY3REZXNjcmlwdG9yEhMKC2FydGlmYWN0X2lkGAEgASgJEhEKCWZvcm1hdF9pZBgCIAEoCRIQCghsYW5ndWFnZRgDIAEoCRIMCgRuYW1lGAQgASgJEhMKC2VudHJ5X2NvdW50GAUgASgEEhEKCWJ5dGVfc2l6ZRgGIAEoBBIOCgZzaGEyNTYYByABKAki2QEKHFZvY2FidWxhcnlBcnRpZmFjdERlc2NyaXB0b3ISEwoLYXJ0aWZhY3RfaWQYASABKAkSEAoIbGFuZ3VhZ2UYAiABKAkSEQoJZG9jdW1lbnRzGAMgASgEEg4KBnRva2VucxgEIAEoBBISCgp0ZXJtX2NvdW50GAUgASgEEhMKC25ncmFtX2NvdW50GAYgASgEEhEKCWJ5dGVfc2l6ZRgHIAEoBBIOCgZzaGEyNTYYCCABKAkSIwobc2VlZF9kaWN0aW9uYXJ5X2FydGlmYWN0X2lkGAkgASgJIhkKF0xpc3REaWN0aW9uYXJpZXNSZXF1ZXN0ImMKGExpc3REaWN0aW9uYXJpZXNSZXNwb25zZRJHCgxkaWN0aW9uYXJpZXMYASADKAsyMS50dXJiby52b2NhYnVsYXJ5LnYxLkRpY3Rpb25hcnlBcnRpZmFjdERlc2NyaXB0b3IiGQoXTGlzdFZvY2FidWxhcmllc1JlcXVlc3QiYwoYTGlzdFZvY2FidWxhcmllc1Jlc3BvbnNlEkcKDHZvY2FidWxhcmllcxgBIAMoCzIxLnR1cmJvLnZvY2FidWxhcnkudjEuVm9jYWJ1bGFyeUFydGlmYWN0RGVzY3JpcHRvciI2Ch9EZWxldGVWb2NhYnVsYXJ5QXJ0aWZhY3RSZXF1ZXN0EhMKC2FydGlmYWN0X2lkGAEgASgJIiIKIERlbGV0ZVZvY2FidWxhcnlBcnRpZmFjdFJlc3BvbnNlIoYBChZJbXBvcnREaWN0aW9uYXJ5SGVhZGVyEhEKCWZvcm1hdF9pZBgBIAEoCRIQCghsYW5ndWFnZRgCIAEoCRIMCgRuYW1lGAMgASgJEhEKCWJ5dGVfc2l6ZRgEIAEoBBIOCgZzaGEyNTYYBSABKAkSFgoOaGFzX2hlYWRlcl9yb3cYBiABKAgicgoXSW1wb3J0RGljdGlvbmFyeVJlcXVlc3QSPQoGaGVhZGVyGAEgASgLMisudHVyYm8udm9jYWJ1bGFyeS52MS5JbXBvcnREaWN0aW9uYXJ5SGVhZGVySAASDwoFY2h1bmsYAiABKAxIAEIHCgVmcmFtZSL+AQoVTGVhcm5Wb2NhYnVsYXJ5SGVhZGVyEhoKEm1pbl90ZXJtX2ZyZXF1ZW5jeRgBIAEoDRIRCgltYXhfdGVybXMYAiABKA0SEQoJbG93ZXJjYXNlGAMgASgIEhgKEGZpbHRlcl9zdG9wd29yZHMYBCABKAgSFgoOaW5jbHVkZV9uZ3JhbXMYBSABKAgSFgoObWluX25ncmFtX3NpemUYBiABKA0SFgoObWF4X25ncmFtX3NpemUYByABKA0SDwoHbWluX3BtaRgIIAEoARIeChZkaWN0aW9uYXJ5X2FydGlmYWN0X2lkGAkgASgJEhAKCGxhbmd1YWdlGAogASgJIicKF0xlYXJuVm9jYWJ1bGFyeURvY3VtZW50EgwKBHRleHQYASABKAkioQEKFkxlYXJuVm9jYWJ1bGFyeVJlcXVlc3QSPAoGaGVhZGVyGAEgASgLMioudHVyYm8udm9jYWJ1bGFyeS52MS5MZWFyblZvY2FidWxhcnlIZWFkZXJIABJACghkb2N1bWVudBgCIAEoCzIsLnR1cmJvLnZvY2FidWxhcnkudjEuTGVhcm5Wb2NhYnVsYXJ5RG9jdW1lbnRIAEIHCgVmcmFtZSIwChlEb3dubG9hZFZvY2FidWxhcnlSZXF1ZXN0EhMKC2FydGlmYWN0X2lkGAEgASgJIsEDChdWb2NhYnVsYXJ5QXJ0aWZhY3RDaHVuaxJHCgpkaWN0aW9uYXJ5GAEgASgLMjEudHVyYm8udm9jYWJ1bGFyeS52MS5EaWN0aW9uYXJ5QXJ0aWZhY3REZXNjcmlwdG9ySAASRwoKdm9jYWJ1bGFyeRgCIAEoCzIxLnR1cmJvLnZvY2FidWxhcnkudjEuVm9jYWJ1bGFyeUFydGlmYWN0RGVzY3JpcHRvckgAEg4KBGRhdGEYAyABKAxIABJQCg9zdWdnZXN0X2xleGljb24YBCABKAsyNS50dXJiby52b2NhYnVsYXJ5LnYxLlN1Z2dlc3RMZXhpY29uQXJ0aWZhY3REZXNjcmlwdG9ySAASVAoRY29ycHVzX3N0YXRpc3RpY3MYBSABKAsyNy50dXJiby52b2NhYnVsYXJ5LnYxLkNvcnB1c1N0YXRpc3RpY3NBcnRpZmFjdERlc2NyaXB0b3JIABJTChF2b3Jvbm9pX2NlbnRyb2lkcxgGIAEoCzI2LnR1cmJvLnZvY2FidWxhcnkudjEuVm9yb25vaUNlbnRyb2lkQXJ0aWZhY3REZXNjcmlwdG9ySABCBwoFZnJhbWUilQEKIFN1Z2dlc3RMZXhpY29uQXJ0aWZhY3REZXNjcmlwdG9yEhMKC2FydGlmYWN0X2lkGAEgASgJEhAKCGxhbmd1YWdlGAIgASgJEhMKC2VudHJ5X2NvdW50GAMgASgEEhIKCnN0ZW1fY291bnQYBCABKAQSEQoJYnl0ZV9zaXplGAUgASgEEg4KBnNoYTI1NhgGIAEoCSIcChpMaXN0U3VnZ2VzdExleGljb25zUmVxdWVzdCJmChtMaXN0U3VnZ2VzdExleGljb25zUmVzcG9uc2USRwoIbGV4aWNvbnMYASADKAsyNS50dXJiby52b2NhYnVsYXJ5LnYxLlN1Z2dlc3RMZXhpY29uQXJ0aWZhY3REZXNjcmlwdG9yIm8KGUJ1aWxkU3VnZ2VzdExleGljb25IZWFkZXISEAoIbGFuZ3VhZ2UYASABKAkSFAoMdG9wX2tfcHJlZml4GAIgASgNEhIKCnRvcF9rX3N0ZW0YAyABKA0SFgoOY291bnRfZG9jX2ZyZXEYBCABKAgiQgoSU3VnZ2VzdE9ic2VydmF0aW9uEg8KB3N1cmZhY2UYASABKAkSDAoEc3RlbRgCIAEoCRINCgVjb3VudBgDIAEoBCLpAQoaQnVpbGRTdWdnZXN0TGV4aWNvblJlcXVlc3QSQAoGaGVhZGVyGAEgASgLMi4udHVyYm8udm9jYWJ1bGFyeS52MS5CdWlsZFN1Z2dlc3RMZXhpY29uSGVhZGVySAASPgoLb2JzZXJ2YXRpb24YAiABKAsyJy50dXJiby52b2NhYnVsYXJ5LnYxLlN1Z2dlc3RPYnNlcnZhdGlvbkgAEkAKCGRvY3VtZW50GAMgASgLMiwudHVyYm8udm9jYWJ1bGFyeS52MS5MZWFyblZvY2FidWxhcnlEb2N1bWVudEgAQgcKBWZyYW1lIkoKFFN1Z2dlc3RQcmVmaXhSZXF1ZXN0EhMKC2FydGlmYWN0X2lkGAEgASgJEg4KBnByZWZpeBgCIAEoCRINCgVsaW1pdBgDIAEoDSJFChVTdXJmYWNlQ29tcGxldGlvbkl0ZW0SDwoHc3VyZmFjZRgBIAEoCRIMCgRzdGVtGAIgASgJEg0KBWNvdW50GAMgASgEIlgKFVN1Z2dlc3RQcmVmaXhSZXNwb25zZRI/Cgtjb21wbGV0aW9ucxgBIAMoCzIqLnR1cmJvLnZvY2FidWxhcnkudjEuU3VyZmFjZUNvbXBsZXRpb25JdGVtIk0KGUxvb2t1cFN0ZW1TdXJmYWNlc1JlcXVlc3QSEwoLYXJ0aWZhY3RfaWQYASABKAkSDAoEc3RlbRgCIAEoCRINCgVsaW1pdBgDIAEoDSIxCg9TdGVtU3VyZmFjZUl0ZW0SDwoHc3VyZmFjZRgBIAEoCRINCgVjb3VudBgCIAEoBCJUChpMb29rdXBTdGVtU3VyZmFjZXNSZXNwb25zZRI2CghzdXJmYWNlcxgBIAMoCzIkLnR1cmJvLnZvY2FidWxhcnkudjEuU3RlbVN1cmZhY2VJdGVtIiwKDlNwZWxsY2hlY2tTcGFuEg0KBXN0YXJ0GAEgASgNEgsKA2VuZBgCIAEoDSLcAQoWU3BlbGxjaGVja1F1ZXJ5UmVxdWVzdBIeChZ2b2NhYnVsYXJ5X2FydGlmYWN0X2lkGAEgASgJEg0KBXF1ZXJ5GAIgASgJEjoKB29mZnNldHMYAyABKA4yKS50dXJiby52b2NhYnVsYXJ5LnYxLlNwZWxsY2hlY2tPZmZzZXRNb2RlEjwKD3Byb3RlY3RlZF9zcGFucxgEIAMoCzIjLnR1cmJvLnZvY2FidWxhcnkudjEuU3BlbGxjaGVja1NwYW4SGQoRbWF4X2VkaXRfZGlzdGFuY2UYBSABKA0ihQEKElNwZWxsY2hlY2tFZGl0SXRlbRIxCgRzcGFuGAEgASgLMiMudHVyYm8udm9jYWJ1bGFyeS52MS5TcGVsbGNoZWNrU3BhbhIQCghvcmlnaW5hbBgCIAEoCRITCgtyZXBsYWNlbWVudBgDIAEoCRIVCg1lZGl0X2Rpc3RhbmNlGAQgASgNIs4BChdTcGVsbGNoZWNrUXVlcnlSZXNwb25zZRIXCg9jb3JyZWN0ZWRfcXVlcnkYASABKAkSEgoKZGlkX2NoYW5nZRgCIAEoCBISCgpjb25maWRlbmNlGAMgASgBEjoKB29mZnNldHMYBCABKA4yKS50dXJiby52b2NhYnVsYXJ5LnYxLlNwZWxsY2hlY2tPZmZzZXRNb2RlEjYKBWVkaXRzGAUgAygLMicudHVyYm8udm9jYWJ1bGFyeS52MS5TcGVsbGNoZWNrRWRpdEl0ZW0iSwoWQ29ycHVzU3RhdGlzdGljc0hlYWRlchIQCghsYW5ndWFnZRgBIAEoCRIRCglkb2NfY291bnQYAiABKAQSDAoEbmFtZRgDIAEoCSI6ChhDb3JwdXNUZXJtRnJlcXVlbmN5RW50cnkSDAoEdGVybRgBIAEoCRIQCghkb2NfZnJlcRgCIAEoBCJaChhDb3JwdXNUZXJtRnJlcXVlbmN5QmF0Y2gSPgoHZW50cmllcxgBIAMoCzItLnR1cmJvLnZvY2FidWxhcnkudjEuQ29ycHVzVGVybUZyZXF1ZW5jeUVudHJ5IqcBCh1JbXBvcnRDb3JwdXNTdGF0aXN0aWNzUmVxdWVzdBI9CgZoZWFkZXIYASABKAsyKy50dXJiby52b2NhYnVsYXJ5LnYxLkNvcnB1c1N0YXRpc3RpY3NIZWFkZXJIABI+CgViYXRjaBgCIAEoCzItLnR1cmJvLnZvY2FidWxhcnkudjEuQ29ycHVzVGVybUZyZXF1ZW5jeUJhdGNoSABCBwoFZnJhbWUiowEKIkNvcnB1c1N0YXRpc3RpY3NBcnRpZmFjdERlc2NyaXB0b3ISEwoLYXJ0aWZhY3RfaWQYASABKAkSEAoIbGFuZ3VhZ2UYAiABKAkSDAoEbmFtZRgDIAEoCRIRCglkb2NfY291bnQYBCABKAQSEgoKdGVybV9jb3VudBgFIAEoBBIRCglieXRlX3NpemUYBiABKAQSDgoGc2hhMjU2GAcgASgJIh0KG0xpc3RDb3JwdXNTdGF0aXN0aWNzUmVxdWVzdCJrChxMaXN0Q29ycHVzU3RhdGlzdGljc1Jlc3BvbnNlEksKCnN0YXRpc3RpY3MYASADKAsyNy50dXJiby52b2NhYnVsYXJ5LnYxLkNvcnB1c1N0YXRpc3RpY3NBcnRpZmFjdERlc2NyaXB0b3IizQEKG1RyYWluVm9yb25vaUNlbnRyb2lkc0hlYWRlchIQCghtb2RlbF9pZBgBIAEoCRIWCg5tb2RlbF9yZXZpc2lvbhgCIAEoCRIUCgxtb2RlbF9zaGEyNTYYAyABKAkSCwoDZGltGAQgASgNEhUKDW51bV9jZW50cm9pZHMYBSABKA0SEQoJbWF4X2l0ZXJzGAYgASgNEgwKBHNlZWQYByABKAQSFAoMdGFnX3NldF9uYW1lGAggASgJEhMKC3RlbXBlcmF0dXJlGAkgASgBIiQKElZvcm9ub2lTYW1wbGVCYXRjaBIOCgZ2YWx1ZXMYASADKAIipQEKHFRyYWluVm9yb25vaUNlbnRyb2lkc1JlcXVlc3QSQgoGaGVhZGVyGAEgASgLMjAudHVyYm8udm9jYWJ1bGFyeS52MS5UcmFpblZvcm9ub2lDZW50cm9pZHNIZWFkZXJIABI4CgViYXRjaBgCIAEoCzInLnR1cmJvLnZvY2FidWxhcnkudjEuVm9yb25vaVNhbXBsZUJhdGNoSABCBwoFZnJhbWUiggIKIVZvcm9ub2lDZW50cm9pZEFydGlmYWN0RGVzY3JpcHRvchITCgthcnRpZmFjdF9pZBgBIAEoCRIQCghtb2RlbF9pZBgCIAEoCRIWCg5tb2RlbF9yZXZpc2lvbhgDIAEoCRIUCgxtb2RlbF9zaGEyNTYYBCABKAkSCwoDZGltGAUgASgNEhUKDW51bV9jZW50cm9pZHMYBiABKA0SFAoMc2FtcGxlX2NvdW50GAcgASgEEhMKC21lYW5fY29zaW5lGAggASgBEhEKCWJ5dGVfc2l6ZRgJIAEoBBIOCgZzaGEyNTYYCiABKAkSFgoOY2x1c3Rlcl9jb3VudHMYCyADKAQiHQobTGlzdFZvcm9ub2lDZW50cm9pZHNSZXF1ZXN0ImkKHExpc3RWb3Jvbm9pQ2VudHJvaWRzUmVzcG9uc2USSQoJY2VudHJvaWRzGAEgAygLMjYudHVyYm8udm9jYWJ1bGFyeS52MS5Wb3Jvbm9pQ2VudHJvaWRBcnRpZmFjdERlc2NyaXB0b3IqgAEKFFNwZWxsY2hlY2tPZmZzZXRNb2RlEh8KG1NQRUxMQ0hFQ0tfT0ZGU0VUX01PREVfVVRGOBAAEiAKHFNQRUxMQ0hFQ0tfT0ZGU0VUX01PREVfVVRGMTYQARIlCiFTUEVMTENIRUNLX09GRlNFVF9NT0RFX0NPREVfUE9JTlQQAjLbDwoWVHVyYm9Wb2NhYnVsYXJ5U2VydmljZRKAAQoVTGlzdERpY3Rpb25hcnlGb3JtYXRzEjEudHVyYm8udm9jYWJ1bGFyeS52MS5MaXN0RGljdGlvbmFyeUZvcm1hdHNSZXF1ZXN0GjIudHVyYm8udm9jYWJ1bGFyeS52MS5MaXN0RGljdGlvbmFyeUZvcm1hdHNSZXNwb25zZSIAEnEKEExpc3REaWN0aW9uYXJpZXMSLC50dXJiby52b2NhYnVsYXJ5LnYxLkxpc3REaWN0aW9uYXJpZXNSZXF1ZXN0Gi0udHVyYm8udm9jYWJ1bGFyeS52MS5MaXN0RGljdGlvbmFyaWVzUmVzcG9uc2UiABJxChBMaXN0Vm9jYWJ1bGFyaWVzEiwudHVyYm8udm9jYWJ1bGFyeS52MS5MaXN0Vm9jYWJ1bGFyaWVzUmVxdWVzdBotLnR1cmJvLnZvY2FidWxhcnkudjEuTGlzdFZvY2FidWxhcmllc1Jlc3BvbnNlIgASiQEKGERlbGV0ZVZvY2FidWxhcnlBcnRpZmFjdBI0LnR1cmJvLnZvY2FidWxhcnkudjEuRGVsZXRlVm9jYWJ1bGFyeUFydGlmYWN0UmVxdWVzdBo1LnR1cmJvLnZvY2FidWxhcnkudjEuRGVsZXRlVm9jYWJ1bGFyeUFydGlmYWN0UmVzcG9uc2UiABJ3ChBJbXBvcnREaWN0aW9uYXJ5EiwudHVyYm8udm9jYWJ1bGFyeS52MS5JbXBvcnREaWN0aW9uYXJ5UmVxdWVzdBoxLnR1cmJvLnZvY2FidWxhcnkudjEuRGljdGlvbmFyeUFydGlmYWN0RGVzY3JpcHRvciIAKAESdQoPTGVhcm5Wb2NhYnVsYXJ5EisudHVyYm8udm9jYWJ1bGFyeS52MS5MZWFyblZvY2FidWxhcnlSZXF1ZXN0GjEudHVyYm8udm9jYWJ1bGFyeS52MS5Wb2NhYnVsYXJ5QXJ0aWZhY3REZXNjcmlwdG9yIgAoARJ2ChJEb3dubG9hZFZvY2FidWxhcnkSLi50dXJiby52b2NhYnVsYXJ5LnYxLkRvd25sb2FkVm9jYWJ1bGFyeVJlcXVlc3QaLC50dXJiby52b2NhYnVsYXJ5LnYxLlZvY2FidWxhcnlBcnRpZmFjdENodW5rIgAwARJ6ChNMaXN0U3VnZ2VzdExleGljb25zEi8udHVyYm8udm9jYWJ1bGFyeS52MS5MaXN0U3VnZ2VzdExleGljb25zUmVxdWVzdBowLnR1cmJvLnZvY2FidWxhcnkudjEuTGlzdFN1Z2dlc3RMZXhpY29uc1Jlc3BvbnNlIgASgQEKE0J1aWxkU3VnZ2VzdExleGljb24SLy50dXJiby52b2NhYnVsYXJ5LnYxLkJ1aWxkU3VnZ2VzdExleGljb25SZXF1ZXN0GjUudHVyYm8udm9jYWJ1bGFyeS52MS5TdWdnZXN0TGV4aWNvbkFydGlmYWN0RGVzY3JpcHRvciIAKAESaAoNU3VnZ2VzdFByZWZpeBIpLnR1cmJvLnZvY2FidWxhcnkudjEuU3VnZ2VzdFByZWZpeFJlcXVlc3QaKi50dXJiby52b2NhYnVsYXJ5LnYxLlN1Z2dlc3RQcmVmaXhSZXNwb25zZSIAEncKEkxvb2t1cFN0ZW1TdXJmYWNlcxIuLnR1cmJvLnZvY2FidWxhcnkudjEuTG9va3VwU3RlbVN1cmZhY2VzUmVxdWVzdBovLnR1cmJvLnZvY2FidWxhcnkudjEuTG9va3VwU3RlbVN1cmZhY2VzUmVzcG9uc2UiABJuCg9TcGVsbGNoZWNrUXVlcnkSKy50dXJiby52b2NhYnVsYXJ5LnYxLlNwZWxsY2hlY2tRdWVyeVJlcXVlc3QaLC50dXJiby52b2NhYnVsYXJ5LnYxLlNwZWxsY2hlY2tRdWVyeVJlc3BvbnNlIgASiQEKFkltcG9ydENvcnB1c1N0YXRpc3RpY3MSMi50dXJiby52b2NhYnVsYXJ5LnYxLkltcG9ydENvcnB1c1N0YXRpc3RpY3NSZXF1ZXN0GjcudHVyYm8udm9jYWJ1bGFyeS52MS5Db3JwdXNTdGF0aXN0aWNzQXJ0aWZhY3REZXNjcmlwdG9yIgAoARJ9ChRMaXN0Q29ycHVzU3RhdGlzdGljcxIwLnR1cmJvLnZvY2FidWxhcnkudjEuTGlzdENvcnB1c1N0YXRpc3RpY3NSZXF1ZXN0GjEudHVyYm8udm9jYWJ1bGFyeS52MS5MaXN0Q29ycHVzU3RhdGlzdGljc1Jlc3BvbnNlIgAShgEKFVRyYWluVm9yb25vaUNlbnRyb2lkcxIxLnR1cmJvLnZvY2FidWxhcnkudjEuVHJhaW5Wb3Jvbm9pQ2VudHJvaWRzUmVxdWVzdBo2LnR1cmJvLnZvY2FidWxhcnkudjEuVm9yb25vaUNlbnRyb2lkQXJ0aWZhY3REZXNjcmlwdG9yIgAoARJ9ChRMaXN0Vm9yb25vaUNlbnRyb2lkcxIwLnR1cmJvLnZvY2FidWxhcnkudjEuTGlzdFZvcm9ub2lDZW50cm9pZHNSZXF1ZXN0GjEudHVyYm8udm9jYWJ1bGFyeS52MS5MaXN0Vm9yb25vaUNlbnRyb2lkc1Jlc3BvbnNlIgBiBnByb3RvMw");
    ImportDictionaryHeaderSchema = /* @__PURE__ */ messageDesc(file_turbo_vocabulary, 12);
    LearnVocabularyHeaderSchema = /* @__PURE__ */ messageDesc(file_turbo_vocabulary, 14);
    LearnVocabularyDocumentSchema = /* @__PURE__ */ messageDesc(file_turbo_vocabulary, 15);
    TurboVocabularyService = /* @__PURE__ */ serviceDesc(file_turbo_vocabulary, 0);
  }
});

// demo/web/src/rpc.ts
var rpc_exports = {};
__export(rpc_exports, {
  analysis: () => analysis,
  base: () => base,
  cancelled: () => cancelled,
  catalog: () => catalog,
  declinedOver: () => declinedOver,
  demo: () => demo,
  describe: () => describe,
  explain: () => explain,
  inference: () => inference,
  refused: () => refused,
  search: () => search,
  setToken: () => setToken,
  token: () => token,
  training: () => training,
  vocabulary: () => vocabulary
});
function token() {
  return sessionStorage.getItem(TOKEN_KEY) ?? "";
}
function setToken(t) {
  if (t) sessionStorage.setItem(TOKEN_KEY, t);
  else sessionStorage.removeItem(TOKEN_KEY);
}
function base() {
  return location.origin;
}
function client(service) {
  return createClient(service, transport);
}
function describe(e) {
  return explain(e).text;
}
function refused(e) {
  const c = ConnectError.from(e).code;
  return c === Code.PermissionDenied || c === Code.Unauthenticated || c === Code.Unimplemented;
}
var TOKEN_KEY, bearer, transport, inference, analysis, search, vocabulary, catalog, training, demo;
var init_rpc = __esm({
  "demo/web/src/rpc.ts"() {
    "use strict";
    init_esm2();
    init_esm3();
    init_errors();
    init_open_inference_grpc_pb();
    init_turbo_analysis_pb();
    init_turbo_demo_pb();
    init_turbo_search_pb();
    init_turbo_training_pb();
    init_turbo_vocabulary_pb();
    init_errors();
    TOKEN_KEY = "turbo-demo-token";
    bearer = (next) => async (req) => {
      const t = token();
      if (t) req.header.set("authorization", `Bearer ${t}`);
      return next(req);
    };
    transport = createConnectTransport({
      baseUrl: base(),
      useBinaryFormat: true,
      useHttpGet: false,
      interceptors: [bearer]
    });
    inference = client(GRPCInferenceService);
    analysis = client(AnalysisService);
    search = client(TurboSearchService);
    vocabulary = client(TurboVocabularyService);
    catalog = client(TurboCatalogService);
    training = client(TurboTrainingService);
    demo = client(DemoService);
  }
});

// demo/web/src/act.ts
function setDisabled(button, off2) {
  disabled.set(button, off2);
  button.disabled = off2 || running.has(button);
}
function hold(stop6, by) {
  const n2 = Math.max(0, (stoppable.get(stop6) ?? 0) + by);
  stoppable.set(stop6, n2);
  stop6.disabled = n2 === 0;
}
async function busy(button, job, stop6) {
  if (running.has(button)) return;
  running.add(button);
  const t0 = performance.now();
  const clock2 = el("span", { class: "elapsed", text: ` ${elapsed(0)}` });
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  button.append(clock2);
  if (stop6) hold(stop6, 1);
  const tick = setInterval(() => clock2.textContent = ` ${elapsed(performance.now() - t0)}`, 100);
  try {
    await job();
  } finally {
    clearInterval(tick);
    clock2.remove();
    button.disabled = disabled.get(button) ?? false;
    button.removeAttribute("aria-busy");
    running.delete(button);
    if (stop6) hold(stop6, -1);
  }
}
function submitter(ev) {
  const by = ev.submitter;
  if (by instanceof HTMLButtonElement) return by;
  return ev.target.querySelector("button[type=submit]");
}
function confirmed(label, question, act3, off2 = "") {
  const box6 = el("span", { class: "confirm" });
  const first = (why = "") => {
    const b = el("button", { type: "button", text: label, title: off2 || void 0 });
    b.disabled = off2 !== "";
    b.addEventListener("click", ask3);
    box6.replaceChildren(b, why ? el("span", { class: "error", role: "alert", text: ` ${why}` }) : "");
    return b;
  };
  const ask3 = () => {
    const yes = el("button", { type: "button", class: "danger", text: "Yes" });
    const no = el("button", { type: "button", text: "Cancel" });
    no.addEventListener("click", () => first().focus());
    yes.addEventListener("click", () => {
      no.disabled = true;
      void busy(yes, async () => {
        try {
          await act3();
          if (box6.isConnected) first();
        } catch (e) {
          first(describe(e)).focus();
        }
      });
    });
    box6.replaceChildren(el("span", { class: "ask", text: question }), " ", yes, " ", no);
    no.focus();
  };
  box6.addEventListener("keydown", (ev) => {
    const no = box6.querySelector(".ask ~ button:not(.danger)");
    if (ev.key === "Escape" && no && !no.disabled) first().focus();
  });
  first();
  return box6;
}
var running, disabled, stoppable;
var init_act = __esm({
  "demo/web/src/act.ts"() {
    "use strict";
    init_dom();
    init_rpc();
    running = /* @__PURE__ */ new WeakSet();
    disabled = /* @__PURE__ */ new WeakMap();
    stoppable = /* @__PURE__ */ new WeakMap();
  }
});

// demo/web/src/permit.ts
function path(m) {
  return `/${m.parent.typeName}/${m.name}`;
}
function set(forwarded, hasUser = true) {
  const was = key();
  writes = forwarded ? new Set(forwarded) : null;
  user = forwarded === null || hasUser;
  for (const [box6, m] of locked) apply(box6, m);
  if (key() !== was) changed.forEach((l) => l());
}
function key() {
  return writes ? `${user} ${[...writes].sort().join(" ")}` : "none";
}
function onChange(l) {
  changed.push(l);
}
function off(m) {
  if (!writes) return "";
  if (!writes.has(path(m))) return `Off: the demo does not forward this write. Start it with --allow ${path(m).slice(1)}`;
  if (!user && m.parent.typeName === FOR_A_USER) return "Off: this acts for a user. Start the demo with --user NAME";
  return "";
}
function apply(box6, m) {
  const why = off(m);
  box6.inert = why !== "";
  box6.classList.toggle("off", why !== "");
  const id = `${box6.id}-off`;
  const old = document.getElementById(id);
  if (!why) return void old?.remove();
  const line2 = old ?? document.createElement("p");
  line2.id = id;
  line2.className = "muted off-why";
  line2.textContent = why;
  if (!old) box6.after(line2);
}
function lock(box6, m) {
  locked.push([box6, m]);
  apply(box6, m);
}
var writes, user, FOR_A_USER, locked, changed;
var init_permit = __esm({
  "demo/web/src/permit.ts"() {
    "use strict";
    writes = null;
    user = true;
    FOR_A_USER = "turbo.training.v1.TurboCatalogService";
    locked = [];
    changed = [];
  }
});

// demo/web/src/sha256.ts
async function sha256Blob(b, progress) {
  const s2 = new Sha256();
  const reader = b.stream().getReader();
  let read = 0;
  for (; ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    s2.update(value);
    read += value.length;
    progress?.(read);
  }
  return s2.hex();
}
var K, Sha256;
var init_sha256 = __esm({
  "demo/web/src/sha256.ts"() {
    "use strict";
    K = new Uint32Array([
      1116352408,
      1899447441,
      3049323471,
      3921009573,
      961987163,
      1508970993,
      2453635748,
      2870763221,
      3624381080,
      310598401,
      607225278,
      1426881987,
      1925078388,
      2162078206,
      2614888103,
      3248222580,
      3835390401,
      4022224774,
      264347078,
      604807628,
      770255983,
      1249150122,
      1555081692,
      1996064986,
      2554220882,
      2821834349,
      2952996808,
      3210313671,
      3336571891,
      3584528711,
      113926993,
      338241895,
      666307205,
      773529912,
      1294757372,
      1396182291,
      1695183700,
      1986661051,
      2177026350,
      2456956037,
      2730485921,
      2820302411,
      3259730800,
      3345764771,
      3516065817,
      3600352804,
      4094571909,
      275423344,
      430227734,
      506948616,
      659060556,
      883997877,
      958139571,
      1322822218,
      1537002063,
      1747873779,
      1955562222,
      2024104815,
      2227730452,
      2361852424,
      2428436474,
      2756734187,
      3204031479,
      3329325298
    ]);
    Sha256 = class {
      h = new Uint32Array([
        1779033703,
        3144134277,
        1013904242,
        2773480762,
        1359893119,
        2600822924,
        528734635,
        1541459225
      ]);
      block = new Uint8Array(64);
      filled = 0;
      total = 0;
      w = new Uint32Array(64);
      update(data) {
        let i = 0;
        this.total += data.length;
        if (this.filled) {
          const take2 = Math.min(64 - this.filled, data.length);
          this.block.set(data.subarray(0, take2), this.filled);
          this.filled += take2;
          i = take2;
          if (this.filled < 64) return this;
          this.compress(this.block, 0);
          this.filled = 0;
        }
        for (; i + 64 <= data.length; i += 64) this.compress(data, i);
        if (i < data.length) {
          this.block.set(data.subarray(i));
          this.filled = data.length - i;
        }
        return this;
      }
      /** The digest as lowercase hex. The hasher is spent. */
      hex() {
        const bits = this.total * 8;
        const pad = new Uint8Array((this.filled < 56 ? 56 : 120) - this.filled + 8);
        pad[0] = 128;
        const dv = new DataView(pad.buffer);
        dv.setUint32(pad.length - 8, Math.floor(bits / 4294967296), false);
        dv.setUint32(pad.length - 4, bits >>> 0, false);
        this.update(pad);
        let out = "";
        for (const v of this.h) out += v.toString(16).padStart(8, "0");
        return out;
      }
      compress(b, at) {
        const w = this.w;
        for (let t = 0; t < 16; t++) {
          const j = at + t * 4;
          w[t] = b[j] << 24 | b[j + 1] << 16 | b[j + 2] << 8 | b[j + 3];
        }
        for (let t = 16; t < 64; t++) {
          const x = w[t - 15];
          const y = w[t - 2];
          const s0 = (x >>> 7 | x << 25) ^ (x >>> 18 | x << 14) ^ x >>> 3;
          const s1 = (y >>> 17 | y << 15) ^ (y >>> 19 | y << 13) ^ y >>> 10;
          w[t] = w[t - 16] + s0 + w[t - 7] + s1 | 0;
        }
        const h = this.h;
        let [a, bb, c, d, e, f, g, hh] = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]];
        for (let t = 0; t < 64; t++) {
          const S1 = (e >>> 6 | e << 26) ^ (e >>> 11 | e << 21) ^ (e >>> 25 | e << 7);
          const ch = e & f ^ ~e & g;
          const t1 = hh + S1 + ch + K[t] + w[t] | 0;
          const S0 = (a >>> 2 | a << 30) ^ (a >>> 13 | a << 19) ^ (a >>> 22 | a << 10);
          const maj = a & bb ^ a & c ^ bb & c;
          const t2 = S0 + maj | 0;
          hh = g;
          g = f;
          f = e;
          e = d + t1 | 0;
          d = c;
          c = bb;
          bb = a;
          a = t1 + t2 | 0;
        }
        h[0] += a;
        h[1] += bb;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
      }
    };
  }
});

// demo/web/src/tabs/licences.ts
var licences_exports = {};
__export(licences_exports, {
  accept: () => accept,
  acceptance: () => acceptance,
  acceptedTable: () => acceptedTable,
  revoke: () => revoke,
  termsBlock: () => termsBlock,
  textSha256: () => textSha256,
  who: () => who
});
function who(r) {
  if (!r.user) return { user: "", canChange: false, why: "read-only: the demo was started without --user" };
  if (!r.admin) return { user: r.user, canChange: false, why: "read-only: the server was started without --admin or --zoo" };
  return { user: r.user, canChange: true, why: "" };
}
function textSha256(text) {
  return new Sha256().update(new TextEncoder().encode(text)).hex();
}
function address(text) {
  let secure2 = false;
  try {
    secure2 = new URL(text).protocol === "https:";
  } catch {
    secure2 = false;
  }
  if (!secure2) return el("code", { text });
  return el("a", { href: text, target: "_blank", rel: "noopener noreferrer", text });
}
function termsBlock(e, t, w, accepted) {
  const sources = e.trainedOn.map((s2) => `${s2.name} (${s2.licence})`).join(", ");
  const facts2 = el(
    "dl",
    {},
    el("dt", { text: "Licence" }),
    el("dd", { text: `${t.licence}, ${e.licenceClass}` }),
    el("dt", { text: "Terms" }),
    el("dd", {}, address(t.text)),
    e.attribution ? [el("dt", { text: "Attribution" }), el("dd", { text: e.attribution })] : null,
    sources ? [el("dt", { text: "Trained on" }), el("dd", { text: sources })] : null
  );
  const notice = el("p", { class: "muted", text: NOTICES[e.licenceClass] ?? "" });
  const body2 = [facts2, notice];
  const refused3 = off(TurboCatalogService.method.recordLicenceAcceptance);
  if (w.canChange && refused3) {
    body2.push(el("p", { class: "muted", text: refused3 }));
  } else if (w.canChange) {
    const read = el("input", { type: "checkbox" });
    const button = el("button", { type: "button", text: `Accept ${t.licence}` });
    button.disabled = true;
    read.addEventListener("change", () => button.disabled = !read.checked);
    button.addEventListener("click", () => void busy(button, () => accepted(t)));
    body2.push(el("label", {}, read, ` I have read the ${t.licence} terms above and accept them`), " ", button);
  } else {
    body2.push(el("p", { class: "muted", text: w.why }));
  }
  return el("details", {}, el("summary", { text: `${t.licence} terms to accept` }), body2);
}
function acceptance(e, t) {
  return {
    licence: t.licence,
    terms: t.licence.startsWith("LicenseRef-") ? t.text : "",
    artifactId: e.id,
    textSha256: textSha256(t.text)
  };
}
async function accept(e, t) {
  const r = await catalog.recordLicenceAcceptance(acceptance(e, t));
  return `${r.user} accepted ${r.accepted?.licence ?? t.licence} at ${when(r.acceptedAt)}.`;
}
function when(seconds) {
  return new Date(Number(seconds) * 1e3).toLocaleString();
}
function acceptedTable(r, w, revoked) {
  if (!w.user) return el("p", { class: "muted", text: w.why });
  if (!r.accepted.length) return el("p", { class: "muted", text: `${w.user} has accepted no terms.` });
  return table(
    ["licence", "terms", "accepted", "on the page of", ""],
    r.accepted.map((a) => {
      const t = a.terms;
      let control = "";
      if (t && w.canChange) {
        control = confirmed("Revoke", `Revoke ${t.licence}?`, () => revoked(t), off(TurboCatalogService.method.revokeLicenceAcceptance));
      }
      return [t?.licence ?? "", t ? address(t.text) : "", when(a.acceptedAt), a.artifactId, control];
    })
  );
}
async function revoke(t) {
  const r = await catalog.revokeLicenceAcceptance({ licence: t.licence, terms: t.licence.startsWith("LicenseRef-") ? t.text : "" });
  return r.wasAccepted ? `${r.user} revoked ${t.licence}.` : `${r.user} had not accepted ${t.licence}.`;
}
var NOTICES;
var init_licences = __esm({
  "demo/web/src/tabs/licences.ts"() {
    "use strict";
    init_turbo_training_pb();
    init_permit();
    init_act();
    init_dom();
    init_rpc();
    init_sha256();
    NOTICES = {
      CLASS_SHARE_ALIKE: "Share-alike: you may use it, and what you share that is built from it carries the same licence. This project does not redistribute it.",
      CLASS_LGPL: "LGPL: you may use it; changes to it that you distribute are released under the LGPL.",
      CLASS_GPL: "GPL: software you distribute that includes it is released under the GPL.",
      CLASS_LOCAL_ONLY: "Local only: restricted or non-commercial terms. It is fetched only from its publisher, stays on this machine, and no model trained on it is shipped. Not for commercial use."
    };
  }
});

// demo/web/src/tabs/analyze.ts
init_turbo_typed_annotations_pb();

// demo/web/src/tabs/analyze-models.ts
function analyzeModels(served2, required) {
  return served2.filter((model3) => {
    if (model3.task === "TASK_OPEN_SPAN") return true;
    if (model3.task !== "TASK_EMBED") return false;
    if (!required.includes("TASK_EMBED")) return !!(model3.vocabulary?.stopwords || model3.vocabulary?.glossary);
    if (required.includes("head.any") && !model3.headSteps.length) return false;
    return !required.includes("embed.sparse") || model3.sparseEmbeddings !== false;
  }).map((model3) => model3.name);
}

// demo/web/src/tabs/ensemble.ts
init_turbo_analysis_pb();
init_dom();
init_turbo_typed_annotations_pb();
var checked = () => Array.from($("ensemble-members").querySelectorAll("input:checked"), (e) => e.value);
function checkpoints(models5) {
  const unique = /* @__PURE__ */ new Map();
  const accelerated = (m) => Number((m.execution?.parts?.encoder?.backend ?? m.execution?.backend ?? 0 /* UNSPECIFIED */) > 1 /* CPU */);
  for (const model3 of models5.filter((m) => m.task === "TASK_OPEN_SPAN")) {
    const hash = model3.checkpointSha256;
    if (!hash) continue;
    const previous = unique.get(hash);
    if (!previous || accelerated(model3) > accelerated(previous) || accelerated(model3) === accelerated(previous) && model3.contextLimit > previous.contextLimit) unique.set(hash, model3);
  }
  return [...unique.values()];
}
function members(primary, models5) {
  const previous = new Set(checked());
  const toggle = input("ensemble-enable");
  const choices = checkpoints(models5);
  const hash = models5.find((m) => m.task === "TASK_OPEN_SPAN" && m.name === primary)?.checkpointSha256;
  $("ensemble-picker").hidden = !choices.length;
  toggle.disabled = choices.length < 2;
  $("ensemble-hint").hidden = choices.length !== 1;
  if (toggle.disabled || !hash) toggle.checked = false;
  $("ensemble-settings").hidden = !toggle.checked;
  const rest2 = choices.filter((m) => m.checkpointSha256 !== hash).map((m) => m.name);
  $("ensemble-members").replaceChildren(...rest2.map((name) => {
    const box6 = el("input", { type: "checkbox", value: name });
    box6.checked = previous.has(name);
    return el("label", {}, box6, name);
  }));
}
function ensembleRequest() {
  if (!input("ensemble-enable").checked) return void 0;
  const additionalModels = checked();
  const minVotes = input("ensemble-quorum").valueAsNumber;
  if (!additionalModels.length || additionalModels.length > 7) throw new Error("Choose one to seven additional voters.");
  if (!Number.isInteger(minVotes) || minVotes < 1 || minVotes > additionalModels.length + 1) {
    throw new Error(`Enter a voting threshold from 1 to ${additionalModels.length + 1}.`);
  }
  return { additionalModels, minVotes };
}
function isVoter(l) {
  return l.id === "turbo:entities" && /^ner-voter-[1-8]$/.test(l.instance);
}
function voterName(r, layer3) {
  const ref = r.provenance.find((p) => p.layer === layer3.id && p.instance === layer3.instance)?.modelRef;
  const m = r.models.find((m2) => m2.modelRef === ref);
  return m?.bundle?.id ?? layer3.instance;
}
function comparison(r) {
  const voters = r.layers.filter(isVoter);
  if (!voters.length) return null;
  const bySpan = /* @__PURE__ */ new Map();
  for (const layer3 of [...voters, ...r.layers.filter((l) => l.id === "turbo:entities" && !l.instance)]) {
    const name = layer3.instance;
    for (const a of layer3.annotations) {
      if (a.value.case !== "entity" || !a.spans.length) continue;
      const start3 = a.spans[0].start, end = a.spans[a.spans.length - 1].end, kind = a.value.value.kind;
      const key4 = `${start3}/${end}/${kind}`;
      const row = bySpan.get(key4) ?? { start: start3, end, kind, names: /* @__PURE__ */ new Set(), kept: false };
      if (isVoter(layer3)) row.names.add(name);
      else row.kept = true;
      bySpan.set(key4, row);
    }
  }
  const rows4 = [...bySpan.values()].filter((e) => e.names.size < voters.length).sort((a, b) => a.start - b.start || b.end - a.end || a.kind.localeCompare(b.kind));
  const names2 = new Map(voters.map((l) => [l.instance, voterName(r, l)]));
  const devices = voters.map((l) => {
    const ref = r.provenance.find((p) => p.layer === l.id && p.instance === l.instance)?.modelRef;
    const m = r.models.find((m2) => m2.modelRef === ref);
    const exec = m?.execution;
    return `${voterName(r, l)} (${l.status !== 1 /* OK */ ? "unavailable" : exec?.device || "device unreported"})`;
  });
  return el(
    "section",
    { id: "ensemble-disagreements" },
    el("h3", { text: "Model disagreements" }),
    el("p", { class: "muted", text: devices.join(" \xB7 ") }),
    rows4.length ? el("p", { text: "Each row shows an exact span or label the models disagreed on. Overlapping spans with the same label can vote together." }) : null,
    table(["Document span", "UTF-16 offsets", "Label", "Exact span proposed by", "In consensus"], rows4.map((e) => [
      r.rawText.slice(e.start, e.end),
      `${e.start}\u2013${e.end}`,
      e.kind,
      [...e.names].map((n2) => names2.get(n2) ?? n2).join(", "),
      e.kept ? "Yes" : "No"
    ]), "", voters.some((l) => l.status !== 1 /* OK */) ? "A voter did not finish." : "All voters proposed the same spans and labels.")
  );
}

// demo/web/src/tabs/analyze.ts
init_act();
init_dom();

// demo/web/src/doc.ts
init_turbo_typed_annotations_pb();
var PLACED = ["turbo:embeddings<turbo:chunks>", "turbo:embeddings<turbo:sentences>"];
function hasVectors(layers) {
  return layers.some((l) => PLACED.includes(l.layer) && l.instance === "" && l.status === 1 /* OK */ && l.items > 0);
}
var current = null;
var listeners = [];
function doc() {
  return current;
}
function setDoc(d) {
  current = d;
  for (const l of listeners) l(d);
}
function onDoc(l) {
  listeners.push(l);
}

// demo/web/src/marks.ts
function layerKey(layer3, instance) {
  return `${layer3}#${instance}`;
}
function layerName(layer3, instance) {
  return instance ? `${layer3} [${instance}]` : layer3;
}
var NAMING = ["entities", "pii", "numbers", "language"];
function names(layer3) {
  const l = layer3.toLowerCase();
  return NAMING.some((n2) => l.includes(n2));
}
var ORDER = ["subwords", "tokens", "sentences", "chunks", "structure"];
function rank(a) {
  if (names(a.layer) && a.label) return 0;
  const at = ORDER.findIndex((n2) => a.layer.toLowerCase().includes(n2));
  return at < 0 ? ORDER.length + 1 : at + 1;
}
function colourOf(a) {
  if (names(a.layer) && a.label) return { key: `label:${a.label}`, name: a.label };
  return { key: `layer:${layerKey(a.layer, a.instance)}`, name: layerName(a.layer, a.instance) };
}
function kept2(anns, filter2) {
  return filter2.size ? anns.filter((a) => filter2.has(layerKey(a.layer, a.instance))) : anns;
}
function painted(anns, filter2, lead) {
  let show4 = kept2(anns, filter2);
  if (!filter2.size && lead !== "all") show4 = show4.filter((a) => lead === "naming" ? rank(a) === 0 : sentence2(a));
  return [...show4].sort((x, y) => rank(x) - rank(y));
}
function sentence2(a) {
  return a.layer.toLowerCase().includes("sentences");
}
function leadOf(segs) {
  if (segs.some((s2) => s2.annotations.some((a) => rank(a) === 0))) return "naming";
  return segs.some((s2) => s2.annotations.some(sentence2)) ? "sentences" : "all";
}
function legend(segs, filter2) {
  const any = leadOf(segs);
  const out = /* @__PURE__ */ new Map();
  const seen2 = /* @__PURE__ */ new Set();
  for (const s2 of segs) {
    for (const a of painted(s2.annotations, filter2, any)) {
      const c = colourOf(a);
      let sw = out.get(c.key);
      if (!sw) {
        sw = { key: c.key, name: c.name, index: out.size, items: 0 };
        out.set(c.key, sw);
      }
      const item = `${layerKey(a.layer, a.instance)}#${a.item}`;
      if (!seen2.has(`${c.key} ${item}`)) {
        seen2.add(`${c.key} ${item}`);
        sw.items++;
      }
    }
  }
  return [...out.values()];
}
function found(segs) {
  const items = /* @__PURE__ */ new Map();
  for (const s2 of segs) {
    for (const a of s2.annotations) {
      if (rank(a) !== 0) continue;
      const key4 = `${layerKey(a.layer, a.instance)}#${a.item}`;
      const it = items.get(key4);
      if (it) it.text += s2.text;
      else items.set(key4, { label: a.label, text: s2.text });
    }
  }
  const groups3 = /* @__PURE__ */ new Map();
  for (const it of items.values()) {
    const text = it.text.trim();
    const list6 = groups3.get(it.label) ?? [];
    if (text && !list6.includes(text)) list6.push(text);
    groups3.set(it.label, list6);
  }
  return [...groups3].map(([label, texts2]) => ({ label, texts: texts2 }));
}

// demo/web/src/learn/figures/annotated.ts
init_dom();
var COLOURS = 8;
function colour(index) {
  return `var(--m${index % COLOURS})`;
}
function tip(anns) {
  return anns.map((a) => `${a.layer}${a.instance ? ` (${a.instance})` : ""}${a.label ? `: ${a.label}` : ""}${a.score ? ` ${a.score.toFixed(3)}` : ""}`).join("\n");
}
function inspect(text, anns) {
  return [
    el("p", {}, el("span", { class: "quote", text })),
    table(["layer", "instance", "label", "score", "item"], anns.map((a) => [a.layer, a.instance, a.label, a.score ? a.score.toFixed(3) : "", String(a.item)]))
  ];
}
function annotated(segs, filter2) {
  const any = leadOf(segs);
  const swatches = legend(segs, filter2);
  const index = new Map(swatches.map((s2) => [s2.key, s2.index]));
  const panel = el("div", { class: "inspect", "aria-live": "polite" }, el("p", { class: "muted", text: "Pick a marked stretch of text to list what is annotated on it." }));
  const text = el("div", { class: "doc" });
  let picked2 = null;
  for (const s2 of segs) {
    const paint = painted(s2.annotations, filter2, any);
    if (!paint.length) {
      text.append(s2.text);
      continue;
    }
    const lead = paint[0];
    const second = paint.find((a) => colourOf(a).key !== colourOf(lead).key);
    const style = `--mark: ${colour(index.get(colourOf(lead).key) ?? 0)}${second ? `; --under: ${colour(index.get(colourOf(second).key) ?? 0)}` : ""}`;
    const cls = `${lead.item % 2 ? "alt" : ""}${second ? " under" : ""}`.trim();
    const mark = el("mark", { class: cls || void 0, style, title: tip(s2.annotations), tabindex: "0", role: "button", text: s2.text });
    const show4 = () => {
      picked2?.classList.remove("picked");
      picked2 = mark;
      mark.classList.add("picked");
      panel.replaceChildren(...inspect(s2.text, s2.annotations));
    };
    mark.addEventListener("click", show4);
    mark.addEventListener("focus", show4);
    text.append(mark);
  }
  const key4 = swatches.length ? el("div", { class: "legend" }, swatches.map((s2) => el("span", { class: "swatch", style: `--mark: ${colour(s2.index)}` }, el("i", {}), ` ${s2.name} `, el("span", { class: "muted", text: String(s2.items) })))) : el("p", { class: "muted", text: "Nothing is marked: pick a layer above to mark it in the text." });
  return el("div", { class: "annotated" }, key4, text, panel);
}
function foundList(segs) {
  const groups3 = found(segs);
  if (!groups3.length) return null;
  return el(
    "div",
    { class: "found" },
    el("h3", { text: "Found" }),
    el("dl", {}, groups3.map((g) => [el("dt", { text: `${g.label} (${g.texts.length})` }), el("dd", { text: g.texts.join(", ") })]))
  );
}

// demo/web/src/tabs/analyze.ts
init_rpc();

// demo/web/src/latest.ts
function latest() {
  let n2 = 0;
  return () => {
    const mine = ++n2;
    return () => mine === n2;
  };
}

// demo/web/src/state.ts
init_permit();
init_rpc();

// demo/web/src/status.ts
function stale(was, now) {
  if (was === null) return true;
  if (was.up !== now.up) return true;
  return now.up && now.ready && !was.ready;
}

// demo/web/src/state.ts
var current2 = null;
var listeners2 = [];
var failures = [];
function capabilities() {
  if (!current2) {
    const mine = analysis.capabilities({});
    current2 = mine;
    mine.then(
      (c) => current2 === mine && listeners2.forEach((l) => l(c)),
      (e) => current2 === mine && failures.forEach((l) => l(e))
    );
  }
  return current2;
}
async function refresh() {
  current2 = null;
  for (; ; ) {
    const mine = capabilities();
    try {
      const c = await mine;
      if (current2 === mine) return c;
    } catch (e) {
      if (current2 === mine) throw e;
    }
  }
}
function onCapabilities(l) {
  listeners2.push(l);
}
function onCapabilitiesFailed(l) {
  failures.push(l);
}
function bundles(c, task) {
  return c.bundles.filter((b) => b.task === task).map((b) => b.name);
}
var last = null;
var watchers = [];
var readers = [];
function reachable() {
  return last === null ? null : last.up;
}
function setStatus(up, ready) {
  const was = last;
  last = { up, ready: up && ready };
  if (was === null || was.up !== up) watchers.forEach((l) => l(up, was === null ? null : was.up));
  if (stale(was, last)) readers.forEach((l) => l());
}
function onReachable(l) {
  watchers.push(l);
}
function onServed(l) {
  readers.push(l);
  if (last !== null) l();
}
function whyNone(what) {
  return reachable() === false ? "the server is not reachable" : `no ${what} is served`;
}
var freshPermits = latest();
async function permits() {
  const mine = freshPermits();
  try {
    const d = await demo.describe({}, { signal: AbortSignal.timeout(3e3) });
    if (mine()) set(d.forwardedWrites, d.hasUser);
  } catch {
    if (mine()) set(null);
  }
}

// demo/web/src/tabs/analyze.ts
var running2 = null;
var page = 0;
var filter = /* @__PURE__ */ new Set();
var shape = null;
var served = [];
var profiles = /* @__PURE__ */ new Map();
var openSpanModels = /* @__PURE__ */ new Set();
var relationModels = /* @__PURE__ */ new Set();
var select = (id) => $(id);
function statusName(s2) {
  return LayerWireStatus[s2] ?? String(s2);
}
function layerRows(layers) {
  return table(
    ["layer", "instance", "status", "items", "annotator"],
    [...layers.values()].map((l) => [
      l.layer,
      l.instance,
      el("span", { class: l.status === 1 /* OK */ ? "" : "error", text: statusName(l.status), title: l.error ? LayerErrorKind[l.error.kind] : "" }),
      String(l.items),
      `${l.annotator} ${l.version}`.trim()
    ])
  );
}
function stop() {
  running2?.abort();
  running2 = null;
}
var settle = null;
async function run() {
  stop();
  const ac = new AbortController();
  running2 = ac;
  const note5 = $("analyze-note");
  const steps2 = $("analyze-steps");
  const layersBox = $("analyze-layers");
  steps2.replaceChildren();
  layersBox.replaceChildren();
  $("analyze-window").replaceChildren();
  $("analyze-export-out").replaceChildren();
  setDoc(null);
  let graph = null;
  let views2 = [];
  let source = "";
  const layers = /* @__PURE__ */ new Map();
  const t0 = performance.now();
  let shown3 = false;
  let failure3 = "";
  settle = null;
  say(note5, "Analyzing\u2026", "busy");
  try {
    if (!document.getElementById("analyze-text").value.trim()) throw new Error("Enter a document first.");
    const model3 = select("analyze-model").value;
    const open3 = openSpanModels.has(model3);
    const relationModel = open3 && relationModels.size ? select("analyze-relation-model").value : "";
    const labels = $("analyze-labels").value.split(",").map((label) => label.trim()).filter(Boolean);
    const relationLabels = $("analyze-relation-labels").value.split(",").map((label) => label.trim()).filter(Boolean);
    const threshold = $("analyze-threshold").valueAsNumber;
    const relationThreshold = $("analyze-relation-threshold").valueAsNumber;
    const guidelineText = $("analyze-guidelines").value.trim();
    const guidelineMap = /* @__PURE__ */ new Map();
    for (const line2 of guidelineText ? guidelineText.split("\n") : []) {
      const at = line2.indexOf("=");
      if (at < 1 || at === line2.length - 1) throw new Error("Use label=prompt on each guideline line.");
      const label = line2.slice(0, at).trim();
      if (guidelineMap.has(label)) throw new Error(`Duplicate guideline for ${label}.`);
      guidelineMap.set(label, line2.slice(at + 1).trim());
    }
    const prompts = guidelineText ? labels.map((label) => guidelineMap.get(label) ?? label) : [];
    if (open3 && labels.length === 0) throw new Error("Enter at least one open-span label.");
    if (open3 && !Number.isFinite(threshold)) throw new Error("Enter a threshold from 0 to 1.");
    if (relationModel && !open3) throw new Error("Select an open-span entity model before running relations.");
    if (relationModel && relationLabels.length === 0) throw new Error("Enter at least one relation label.");
    if (relationModel && !Number.isFinite(relationThreshold)) throw new Error("Enter a relation threshold from 0 to 1.");
    const pipelineSteps = open3 || relationModel ? ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"] : [];
    if (open3) pipelineSteps.push("turbo:gliner");
    if (relationModel) pipelineSteps.push("turbo:zero-shot-relations");
    const req = {
      docId: "page",
      text: document.getElementById("analyze-text").value,
      profile: open3 ? "" : select("analyze-profile").value,
      model: model3,
      relationModel,
      offsets: 1 /* UTF16 */,
      steps: pipelineSteps,
      openSpan: open3 ? { ensemble: ensembleRequest(), labels, prompts, threshold, tokenWindows: $("analyze-token-windows").checked, nested: $("analyze-nested").checked } : void 0,
      relations: relationModel ? {
        labels: relationLabels.map((name) => ({ name })),
        threshold: relationThreshold,
        withinSentence: $("analyze-relation-sentence").checked
      } : void 0
    };
    for await (const ev of analysis.analyzeDocumentProgressive(req, { signal: ac.signal })) {
      const ms = (performance.now() - t0).toFixed(1);
      const e = ev.event;
      if (e.case === "started") {
        steps2.append(el("li", { class: "muted", text: `started: ${e.value.stepIds.join(" \u2192 ")}` }));
      } else if (e.case === "layersReady") {
        const b = e.value;
        for (const l of b.layers) layers.set(`${l.layer}#${l.instance}`, l);
        steps2.append(
          el(
            "li",
            {},
            el("span", { class: "badge", text: `${(Number(b.durationUs) / 1e3).toFixed(2)} ms` }),
            ` ${b.completedStep} (stage ${b.stage}, ${b.layers.length} layers, at ${ms} ms)`
          )
        );
        if (b.graph.length) graph = b.graph;
        layersBox.replaceChildren(layerRows(layers));
        if (!shown3) settle = reveal(layersBox.closest(".results"));
        shown3 = true;
      } else if (e.case === "stepFailed") {
        const f = e.value;
        failure3 ||= f.failure?.message || f.stepId;
        steps2.append(
          el("li", { class: "error", text: `${f.stepId} failed: ${f.failure?.message ?? ""}; skipped ${f.skippedDependents.join(", ") || "nothing"}` })
        );
      } else if (e.case === "complete") {
        graph = e.value.graph;
        views2 = e.value.views;
        source = e.value.sourceText;
        for (const l of e.value.layers) layers.set(`${l.layer}#${l.instance}`, l);
        layersBox.replaceChildren(layerRows(layers));
        steps2.append(el("li", { class: "muted", text: `complete at ${ms} ms, ${graph.length} graph bytes` }));
      }
    }
    if (failure3) say(note5, failure3, "error");
    else say(note5, "");
    if (graph) setDoc({ graph, views: views2, source, vectors: hasVectors([...layers.values()]) });
  } catch (e) {
    say(note5, explain(e));
  } finally {
    if (running2 === ac) running2 = null;
  }
}
function lanesView(w) {
  const box6 = el("div", { class: "lanes" });
  for (const lane of w.heatmapLanes) {
    const top = Math.max(1, ...lane.buckets.map((b) => Math.abs(b.score) || b.count));
    box6.append(
      el(
        "div",
        { class: "lane" },
        el("span", { class: "lane-name", text: `${lane.id} (${lane.kind})` }),
        el(
          "span",
          { class: "cells" },
          lane.buckets.map((b) => {
            const v = (Math.abs(b.score) || b.count) / top;
            return el("span", { class: "hcell", title: `${b.start}..${b.end}: ${b.count} items, score ${b.score.toFixed(3)}`, style: `opacity: ${(0.1 + 0.9 * v).toFixed(2)}` });
          })
        )
      )
    );
  }
  return box6;
}
var freshWindow = latest();
async function showWindow() {
  const mine = freshWindow();
  const graph = doc()?.graph;
  const box6 = $("analyze-window");
  if (!graph) return void box6.replaceChildren();
  try {
    const picked2 = (shape ?? []).filter((l) => filter.has(layerKey(l.layer, l.instance))).map((l) => ({ layer: l.layer, instance: l.instance }));
    const base2 = { graph, view: 0, offsets: 1 /* UTF16 */, pageSize: 16e3, filterLayerInstances: picked2 };
    const [w, heat] = await Promise.all([
      analysis.inspectDocumentWindow({ ...base2, page }),
      analysis.inspectDocumentWindow({ ...base2, page: 0, heatmapBuckets: 96 })
    ]);
    if (!mine()) return;
    const win = w.window;
    shape = w.summary?.layers ?? [];
    const chips2 = shape.map((l) => {
      const key4 = layerKey(l.layer, l.instance);
      const on = filter.has(key4);
      const b = el("button", { type: "button", class: on ? "chip on" : "chip", "aria-pressed": String(on), text: `${layerName(l.layer, l.instance)} ${l.items}` });
      b.addEventListener("click", () => {
        if (on) filter.delete(key4);
        else filter.add(key4);
        void showWindow();
      });
      return b;
    });
    const list6 = foundList(w.segments);
    $("analyze-found").replaceChildren(...list6 ? [list6] : []);
    const nav = el("div", { class: "nav" });
    const prev = el("button", { type: "button", text: "\u2190 page" });
    const next = el("button", { type: "button", text: "page \u2192" });
    prev.toggleAttribute("disabled", !win || win.page === 0);
    next.toggleAttribute("disabled", !win || win.page + 1 >= win.pageCount);
    prev.addEventListener("click", () => (page = Math.max(0, page - 1), void showWindow()));
    next.addEventListener("click", () => (page += 1, void showWindow()));
    nav.append(prev, el("span", { class: "muted", text: win ? ` page ${win.page + 1} of ${win.pageCount}, units ${win.start}..${win.end} ` : "" }), next);
    const s2 = w.summary;
    box6.replaceChildren(
      el("h3", { text: "Document" }),
      s2 ? el("p", { class: "muted", text: `${s2.totalBytes} bytes, ${s2.totalUnits} UTF-16 units, ${s2.viewCount} views, ${s2.layerCount} layers. Pick layer instances to filter text annotations.` }) : "",
      el("div", { class: "chips" }, chips2),
      nav,
      annotated(w.segments, filter),
      el("h3", { text: "Heatmap" }),
      heatKey("One row per layer, the document from start to end in 96 steps. Stronger colour is more items or a higher score in that step, relative to the row's greatest."),
      lanesView(heat)
    );
    settle?.();
    settle = null;
  } catch (e) {
    if (!mine()) return;
    box6.replaceChildren(failed(explain(e)));
  }
}
async function exportDoc() {
  const out = $("analyze-export-out");
  const graph = doc()?.graph;
  if (!graph) {
    out.replaceChildren(el("p", { class: "error", text: "Analyze a document first." }));
    return;
  }
  try {
    const r = await analysis.formatDocument({ docId: "page", graph, formatId: select("analyze-format").value, offsets: 1 /* UTF16 */ });
    const name = `document${r.fileExtension.startsWith(".") ? "" : "."}${r.fileExtension}`;
    const save = el("button", { type: "button", text: `Download ${name}` });
    save.addEventListener("click", () => download(name, [r.content], r.mediaType));
    const text = r.mediaType.startsWith("text/") || r.mediaType.includes("csv") || r.mediaType.includes("ld+");
    out.replaceChildren(save, text ? el("pre", { class: "export", text: new TextDecoder().decode(r.content) }) : el("p", { class: "muted", text: `${r.content.length} bytes of ${r.mediaType}` }));
  } catch (e) {
    out.replaceChildren(failed(explain(e)));
  }
}
var formatsFailed = false;
var freshFormats = latest();
async function loadFormats() {
  const mine = freshFormats();
  try {
    const f = await analysis.listOutputFormats({});
    if (!mine()) return;
    options(select("analyze-format"), f.formats.map((x) => x.formatId), f.formats.map((x) => `${x.displayName} (${x.mediaType})`), "the server lists no format");
    if (formatsFailed) say($("analyze-note"), "");
    formatsFailed = false;
  } catch (e) {
    if (!mine()) return;
    const down2 = reachable() === false;
    if (!select("analyze-format").value) options(select("analyze-format"), [], void 0, down2 ? "the server is not reachable" : "the formats could not be listed");
    formatsFailed = !down2;
    if (!down2) say($("analyze-note"), explain(e));
  }
}
function groups() {
  members(select("analyze-model").value, served);
  $("analyze-open-span").hidden = !openSpanModels.has(select("analyze-model").value);
  $("analyze-relation-pick").hidden = !openSpanModels.has(select("analyze-model").value) || relationModels.size === 0;
  $("analyze-relation").hidden = !openSpanModels.has(select("analyze-model").value) || relationModels.size === 0 || select("analyze-relation-model").value === "";
}
function modelOptions() {
  const required = profiles.get(select("analyze-profile").value) ?? [];
  const models5 = analyzeModels(served, required);
  options(select("analyze-model"), ["", ...models5], [required.includes("TASK_EMBED") ? "automatic" : "none", ...models5]);
}
function init2() {
  const go2 = $("analyze-run");
  go2.addEventListener("click", () => void busy(go2, run, $("analyze-stop")));
  $("analyze-stop").addEventListener("click", stop);
  const format = $("analyze-export");
  format.addEventListener("click", () => void busy(format, exportDoc));
  onDoc(() => {
    page = 0;
    filter = /* @__PURE__ */ new Set();
    shape = null;
    $("analyze-found").replaceChildren();
    void showWindow();
  });
  onCapabilities((c) => {
    served = c.bundles;
    openSpanModels = new Set(bundles(c, "TASK_OPEN_SPAN"));
    relationModels = new Set(bundles(c, "TASK_RELATION"));
    profiles = new Map(c.profiles.map((p) => [p.name, p.requiredBundles]));
    options(select("analyze-profile"), ["", ...c.profiles.map((p) => p.name)], ["default", ...c.profiles.map((p) => `${p.name} v${p.version}`)]);
    modelOptions();
    options(select("analyze-relation-model"), ["", ...relationModels], ["none", ...relationModels]);
    groups();
  });
  $("ensemble-enable").addEventListener("change", () => {
    const model3 = select("analyze-model");
    if ($("ensemble-enable").checked && !openSpanModels.has(model3.value)) {
      model3.value = checkpoints(served)[0]?.name ?? "";
    }
    groups();
  });
  select("analyze-profile").addEventListener("change", () => {
    modelOptions();
    groups();
  });
  select("analyze-model").addEventListener("change", groups);
  select("analyze-relation-model").addEventListener("change", groups);
  let filled = false;
  onCapabilities(() => filled = true);
  onReachable((up) => {
    if (filled || up) return;
    for (const id of ["analyze-profile", "analyze-model", "analyze-relation-model", "analyze-format"]) options(select(id), [], void 0, "the server is not reachable");
  });
  onServed(() => void loadFormats());
}

// demo/web/src/tabs/collections.ts
init_act();
init_dom();
init_turbo_search_pb();
init_permit();
init_rpc();
var watching = null;
var note = () => $("coll-note");
var freshList = latest();
async function list() {
  const mine = freshList();
  const box6 = $("coll-list");
  try {
    const r = await search.listCollections({});
    if (!mine()) return;
    box6.replaceChildren(
      r.collections.length ? table(
        ["collection", "units", "mean length", "vocabulary", "alert at", "top terms", ""],
        r.collections.map((c) => [
          c.collectionName,
          String(c.totalUnits),
          c.meanLength.toFixed(1),
          String(c.vocabularySize),
          c.oovAlertThreshold.toFixed(2),
          c.topTerms.slice(0, 6).map((t) => `${t.term} ${t.documentFrequency}`).join(", "),
          remove(c.collectionName)
        ])
      ) : el("p", { class: "muted", text: "No collection yet: set one, or create an index with a collection name." })
    );
  } catch (e) {
    if (!mine()) return;
    box6.replaceChildren(el("p", { class: "error", text: reachable() === false ? "The server is not reachable, so its collections cannot be listed." : describe(e) }));
  }
}
function remove(name) {
  return confirmed("Delete", `Delete ${name}?`, async () => {
    await search.deleteCollection({ collectionName: name });
    await list();
  }, off(TurboSearchService.method.deleteCollection));
}
async function set2(ev) {
  ev.preventDefault();
  const name = input("coll-name").value.trim();
  if (!name) return say(note(), "Name the collection.", "error");
  await busy(submitter(ev), async () => {
    try {
      const r = await search.setCollection({
        collectionName: name,
        baselineTerms: input("coll-baseline").value.split(" ").map((t) => t.trim()).filter((t) => t.length),
        oovAlertThreshold: Math.min(1, Math.max(0, parseFloat(input("coll-threshold").value) || 0))
      });
      say(note(), `Set ${r.collection?.collectionName ?? name}.`);
      await list();
    } catch (e) {
      say(note(), explain(e));
    }
  });
}
function event(ev) {
  const r = ev.report;
  const at = (/* @__PURE__ */ new Date()).toLocaleTimeString();
  if (!r) return el("li", { text: `${at} ${ev.collectionName} from ${ev.sourceIndex}: no report` });
  return el(
    "li",
    {},
    el("span", { class: "badge", text: `OOV ${(r.oovRatio * 100).toFixed(1)}%` }),
    ` ${at} ${ev.collectionName} from ${ev.sourceIndex}: coverage ${(r.vocabularyCoverage * 100).toFixed(1)}%, ${r.totalUnits} units`,
    r.newTerms.length ? el("div", { class: "muted", text: `new: ${r.newTerms.slice(0, 24).join(" ")}${r.newTerms.length > 24 ? ` \u2026 ${r.newTerms.length} in all` : ""}` }) : ""
  );
}
async function watch() {
  const name = input("coll-name").value.trim();
  if (!name) return say(note(), "Name the collection to watch.", "error");
  const log = $("coll-events");
  await busy($("coll-watch"), async () => {
    stop2();
    const ac = new AbortController();
    watching = ac;
    say(note(), `Watching ${name}: index documents into an index of this collection to see its drift.`, "busy");
    try {
      for await (const ev of search.watchCollection({ collectionName: name, minOovRatio: Math.max(0, parseFloat(input("coll-min").value) || 0) }, { signal: ac.signal })) {
        log.prepend(event(ev));
        void list();
      }
      say(note(), "The server ended the watch.");
    } catch (e) {
      if (cancelled(e)) say(note(), "Stopped watching.");
      else say(note(), explain(e));
    } finally {
      if (watching === ac) watching = null;
    }
  }, $("coll-stop"));
}
function stop2() {
  watching?.abort();
  watching = null;
}
function init3() {
  $("coll-set").addEventListener("submit", set2);
  const setButton = $("coll-set").querySelector("button[type=submit]");
  const gate = () => {
    const why = off(TurboSearchService.method.setCollection);
    setDisabled(setButton, why !== "");
    setButton.title = why;
  };
  gate();
  onChange(() => {
    gate();
    void list();
  });
  const again = $("coll-refresh");
  again.addEventListener("click", () => void busy(again, list));
  onServed(() => void list());
  $("coll-watch").addEventListener("click", () => void watch());
  $("coll-stop").addEventListener("click", stop2);
}

// demo/web/src/tabs/drawer.ts
init_turbo_typed_annotations_pb();

// demo/web/src/brief.ts
var LISTED = 6;
var TEXT = 48;
function scalar(v) {
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(4)));
  if (typeof v === "bigint") return v.toString();
  if (typeof v === "boolean") return v ? "true" : "";
  if (typeof v === "string") return v.length > TEXT ? `"${v.slice(0, TEXT - 1)}\u2026"` : `"${v}"`;
  if (v instanceof Uint8Array) return `${v.length} bytes`;
  return "";
}
function unset(v) {
  return v === void 0 || v === 0 || v === "" || v === false || v === 0n || v instanceof Uint8Array && v.length === 0;
}
function enumName(e, n2) {
  const v = e.value[n2];
  if (!v) return String(n2);
  const pre = e.sharedPrefix ?? "";
  return v.name.toLowerCase().startsWith(pre) ? v.name.slice(pre.length) : v.name;
}
function list2(f, v, depth) {
  if (f.listKind === "message") {
    const shown3 = v.slice(0, depth >= 2 ? 0 : 3).map((m) => `{${brief(f.message, m, depth + 1)}}`);
    return `[${v.length}]${shown3.length ? ` ${shown3.join(" ")}${v.length > shown3.length ? " \u2026" : ""}` : ""}`;
  }
  const one2 = (x) => f.listKind === "enum" ? enumName(f.enum, x) : scalar(x);
  return `[${v.slice(0, LISTED).map(one2).join(", ")}${v.length > LISTED ? `, \u2026 ${v.length} in all` : ""}]`;
}
function field(f, v, depth) {
  switch (f.fieldKind) {
    case "scalar":
      return unset(v) && !f.proto.proto3Optional ? "" : scalar(v);
    case "enum":
      return v === void 0 ? "" : enumName(f.enum, v);
    case "message":
      if (v === void 0) return "";
      return depth >= 2 ? "{\u2026}" : `{${brief(f.message, v, depth + 1)}}`;
    case "list":
      return v.length ? list2(f, v, depth) : "";
    case "map": {
      const n2 = Object.keys(v).length;
      return n2 ? `{${n2} entries}` : "";
    }
  }
}
function brief(desc, m, depth = 0, skip = []) {
  const out = [];
  for (const member of desc.members) {
    if (skip.includes(member.localName)) continue;
    if (member.kind === "oneof") {
      const o = m[member.localName];
      const f = o?.case ? member.fields.find((x) => x.localName === o.case) : void 0;
      if (f) out.push(`${f.localName} ${field(f, o?.value, depth) || "{}"}`);
      continue;
    }
    const s2 = field(member, m[member.localName], depth);
    if (s2) out.push(`${member.localName} ${s2}`);
  }
  return out.join(", ");
}

// demo/web/src/tabs/drawer.ts
init_dom();
init_rpc();

// demo/web/src/tabs/xray.ts
init_turbo_typed_annotations_pb();
init_dom();
init_rpc();

// demo/web/src/learn/figures/xray.ts
init_turbo_analysis_pb();
init_dom();
function runs(x) {
  const text = el("div", { class: "doc xray" });
  for (const r of x.runs) {
    const where2 = `${r.parentStart}..${r.parentEnd} \u2192 ${r.childStart}..${r.childEnd}`;
    if (r.kind === 0 /* EQUAL */) text.append(r.childText);
    else if (r.kind === 2 /* INSERTED */) text.append(el("ins", { title: `inserted ${where2}`, text: r.childText }));
    else if (r.kind === 3 /* DELETED */) text.append(el("del", { title: `deleted ${where2}`, text: r.parentText }));
    else text.append(el("del", { title: `replaced ${where2}`, text: r.parentText }), el("ins", { title: `replaced ${where2}`, text: r.childText }));
  }
  return text;
}
function xray(x, unitName) {
  const edits2 = x.runs.filter((r) => r.kind !== 0 /* EQUAL */).length;
  return [
    el("p", { class: "muted", text: `${edits2} edits from view ${x.fromView} to view ${x.toView}, offsets in ${unitName}. Hover an edit for its spans.` }),
    runs(x),
    el("h3", { text: "Steps" }),
    table(
      ["view", "parent", "instance", "annotator", "edits", "bytes in", "bytes out"],
      x.steps.map((s2) => [String(s2.view), s2.parentView === void 0 ? "" : String(s2.parentView), s2.instance, `${s2.annotator} ${s2.version}`, String(s2.editCount), String(s2.parentBytes), String(s2.childBytes)])
    )
  ];
}

// demo/web/src/tabs/xray.ts
var box = () => $("xray-out");
var from = () => $("xray-from");
var to = () => $("xray-to");
var unit = () => $("xray-offsets");
var UNITS = {
  utf8: [0 /* UTF8 */, "UTF-8 bytes"],
  utf16: [1 /* UTF16 */, "UTF-16 units"],
  cp: [2 /* CODE_POINT */, "code points"]
};
function viewName(instance, i) {
  return `${i}: ${instance || "source"}`;
}
var freshRender = latest();
async function render() {
  const mine = freshRender();
  const d = doc();
  if (!d) return void box().replaceChildren(el("p", { class: "muted", text: "Analyze a document first." }));
  if (d.views.length < 2) {
    return void box().replaceChildren(el("p", { class: "muted", text: "This document has one view: the profile ran no normalization step." }));
  }
  const a = parseInt(from().value, 10) || 0;
  const b = parseInt(to().value, 10) || 0;
  const [offsets2, unitName] = UNITS[unit().value] ?? UNITS.utf16;
  try {
    const r = await analysis.inspectDocumentWindow({ graph: d.graph, view: a, offsets: offsets2, pageSize: 1, page: 0, xrayTargetView: b });
    if (!mine()) return;
    const x = r.xray;
    if (!x) return void box().replaceChildren(el("p", { class: "muted", text: "The server gave no X-Ray for these views." }));
    box().replaceChildren(...xray(x, unitName));
  } catch (e) {
    if (!mine()) return;
    box().replaceChildren(failed(explain(e)));
  }
}
function init4() {
  const again = lazy($("analyze-xray"), () => void render());
  onDoc((d) => {
    const views2 = d?.views ?? [];
    const values = views2.map((_, i) => String(i));
    const labels = views2.map((v, i) => viewName(v.instance, i));
    options(from(), values, labels, "analyze a document first");
    options(to(), values, labels, "analyze a document first");
    from().value = "0";
    to().value = String(Math.max(0, views2.length - 1));
    again();
  });
  from().addEventListener("change", () => void render());
  unit().addEventListener("change", () => void render());
  to().addEventListener("change", () => void render());
}

// demo/web/src/tabs/drawer.ts
var PAGE = 200;
var result = null;
var picked = "";
var shown = PAGE;
var box2 = () => $("drawer-out");
var viewSelect = () => $("drawer-view");
function key2(l) {
  return `${l.id}#${l.instance}`;
}
function kindOf(name) {
  return TypedAnnotationSchema.fields.find((f) => f.localName === name)?.message;
}
function rows(r, l) {
  const list6 = l.annotations.slice(0, shown).map((a, i) => {
    const spans = a.spans.map((s2) => `${s2.start}..${s2.end}`).join(" ");
    const text = a.spans.map((s2) => r.rawText.slice(s2.start, s2.end)).join(" \u2026 ");
    const kind = kindOf(a.value.case);
    const detail = kind && a.value.value ? brief(kind, a.value.value) : "";
    return [String(i), spans, el("span", { class: "quote", text }), a.value.case ?? "", a.probability === void 0 ? "" : a.probability.toFixed(3), el("span", { class: "vec", text: detail })];
  });
  const more = el("button", { type: "button", text: `Show ${Math.min(PAGE, l.annotations.length - shown)} more` });
  more.addEventListener("click", () => (shown += PAGE, draw()));
  return el(
    "div",
    {},
    el("p", { class: "muted", text: `${l.annotations.length} annotations on ${l.scope === 0 ? "text" : l.scope === 1 ? "an aligned layer" : "the document"}${l.anchorLayer ? `, anchored to ${l.anchorLayer}` : ""}${l.modelRefs.length ? `, models ${l.modelRefs.join(", ")}` : ""}.` }),
    table(["#", "span", "text", "kind", "p", "fields"], list6, "drawer"),
    l.annotations.length > shown ? more : ""
  );
}
function draw() {
  const r = result;
  if (!r) return;
  const chips2 = r.layers.map((l) => {
    const bad = l.status !== 1 /* OK */;
    const b = el("button", {
      type: "button",
      class: `chip${key2(l) === picked ? " on" : ""}${bad ? " bad" : ""}`,
      title: bad ? `${LayerWireStatus[l.status]}: ${l.error ? LayerErrorKind[l.error.kind] : ""}` : "",
      text: `${l.id}${l.instance ? `#${l.instance}` : ""} ${l.annotations.length}`
    });
    b.addEventListener("click", () => {
      picked = key2(l);
      shown = PAGE;
      draw();
    });
    return b;
  });
  const layer3 = r.layers.find((l) => key2(l) === picked);
  box2().replaceChildren(
    el("p", { class: "muted", text: `${r.layers.length} layers on view ${r.view}. Pick one to open its annotations.` }),
    el("div", { class: "chips" }, chips2),
    layer3 ? rows(r, layer3) : "",
    r.models.length ? el("h3", { text: "Models" }) : "",
    r.models.length ? table(
      ["ref", "annotator", "version", "bundle", "ran on"],
      r.models.map((m) => [m.modelRef, m.annotator, m.version, m.bundle ? `${m.bundle.id}@${m.bundle.revision}` : "", m.execution ? `${m.execution.backend} ${m.execution.device}`.trim() : ""])
    ) : ""
  );
}
var freshRender2 = latest();
async function render2() {
  const mine = freshRender2();
  const d = doc();
  if (!d) return void box2().replaceChildren(el("p", { class: "muted", text: "Analyze a document first." }));
  try {
    const r = await analysis.inspectDocumentGraph({ docId: "page", graph: d.graph, view: parseInt(viewSelect().value, 10) || 0, offsets: 1 /* UTF16 */ });
    if (!mine()) return;
    result = r;
    if (!result.layers.some((l) => key2(l) === picked)) {
      const first = result.layers.find((l) => l.annotations.length);
      picked = first ? key2(first) : "";
    }
    shown = PAGE;
    draw();
  } catch (e) {
    if (!mine()) return;
    result = null;
    box2().replaceChildren(failed(explain(e)));
  }
}
function init5() {
  const again = lazy($("analyze-drawer"), () => void render2());
  onDoc((d) => {
    const views2 = d?.views ?? [];
    options(viewSelect(), views2.map((_, i) => String(i)), views2.map((v, i) => viewName(v.instance, i)), "analyze a document first");
    viewSelect().value = "0";
    again();
  });
  viewSelect().addEventListener("change", () => void render2());
}

// demo/web/src/tabs/embed.ts
init_esm();
init_open_inference_grpc_pb();
init_act();
init_dom();

// demo/web/src/csv.ts
function inert(v) {
  const lead = v.trimStart().charAt(0);
  if (lead !== "=" && lead !== "+" && lead !== "-" && lead !== "@") return v;
  const n2 = v.trim();
  return n2 !== "" && Number.isFinite(Number(n2)) ? v : `'${v}`;
}
function field2(raw) {
  const v = inert(raw);
  const quote = v.includes(",") || v.includes('"') || v.includes("\n") || v.includes("\r") || v.startsWith(" ") || v.endsWith(" ");
  return quote ? `"${v.replaceAll('"', '""')}"` : v;
}
function csv(rows4) {
  return rows4.map((r) => r.map(field2).join(",") + "\r\n").join("");
}
function tsv(rows4) {
  const flat = (v) => v.replaceAll("	", " ").replaceAll("\r\n", " ").replaceAll("\n", " ").replaceAll("\r", " ");
  return rows4.map((r) => r.map((v) => inert(flat(v))).join("	")).join("\n");
}
function fileName(name) {
  let out = "";
  for (const ch of name.normalize("NFC")) {
    const keep = ch.toLowerCase() !== ch.toUpperCase() || ch >= "0" && ch <= "9" || ch > "\x7F";
    out += keep ? ch : out.endsWith("-") || !out ? "" : "-";
  }
  while (out.endsWith("-")) out = out.slice(0, -1);
  return `${out || "result"}.csv`;
}

// demo/web/src/tabs/take.ts
init_dom();
async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = el("textarea", { class: "offscreen", "aria-hidden": "true" });
    area.value = text;
    document.body.append(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}
function take(name, rows4) {
  const copyButton = el("button", { type: "button", class: "small", text: "Copy", title: "Copy as tab-separated rows, which a spreadsheet pastes into cells" });
  const said3 = el("span", { class: "muted", role: "status" });
  copyButton.addEventListener("click", async () => {
    const all = rows4();
    said3.textContent = await copy(tsv(all)) ? `Copied ${all.length - 1} rows.` : "The browser did not allow the copy.";
    setTimeout(() => said3.textContent = "", 4e3);
  });
  const save = el("button", { type: "button", class: "small", text: "Download CSV" });
  save.addEventListener("click", () => download(fileName(name), [csv(rows4())], "text/csv;charset=utf-8"));
  return el("div", { class: "take", "data-take": name }, copyButton, save, said3);
}

// demo/web/src/tabs/embed.ts
init_keep();
init_rpc();

// demo/web/src/heat.ts
function range(m) {
  let lo = Infinity;
  let hi = -Infinity;
  m.forEach(
    (row, i) => row.forEach((v, j) => {
      if (i === j || !Number.isFinite(v)) return;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    })
  );
  return lo <= hi ? [lo, hi] : [0, 1];
}
function place(v, lo, hi) {
  if (!(hi > lo)) return 1;
  return Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
}
function best(m, i) {
  let at = -1;
  m[i].forEach((v, j) => {
    if (j !== i && Number.isFinite(v) && (at < 0 || v > m[i][at])) at = j;
  });
  return at;
}
function strength(t) {
  return 0.06 + 0.8 * t;
}

// demo/web/src/tabs/simtable.ts
init_dom();
var own = true;
function shade(t) {
  return `background: rgba(var(--heat), ${strength(t).toFixed(3)})`;
}
function simTable(labels, sim, name = "Cosine similarity") {
  const [lo, hi] = range(sim);
  const cells = sim.map((row, i) => {
    const top = best(sim, i);
    return row.map((x, j) => el("td", { class: j === top ? "cell best" : "cell", title: j === top ? "this row's best match" : void 0, text: x.toFixed(3) }));
  });
  const paint = () => {
    sim.forEach((row, i) => row.forEach((x, j) => cells[i][j].style.cssText = shade(own ? place(x, lo, hi) : place(x, 0, 1))));
  };
  const pick = el("input", { type: "checkbox" });
  pick.checked = own;
  pick.addEventListener("change", () => {
    own = pick.checked;
    paint();
  });
  paint();
  const table2 = el(
    "table",
    { class: "sim" },
    el("tr", {}, el("th", {}), labels.map((_, j) => el("th", { text: `#${j + 1}` }))),
    labels.map((l, i) => el("tr", {}, el("td", { class: "text", title: l.full, text: `#${i + 1} ${l.short}` }), cells[i]))
  );
  const scale2 = el(
    "div",
    { class: "scale" },
    el("label", {}, pick, ` colour by this matrix's own range, ${lo.toFixed(3)} to ${hi.toFixed(3)}`),
    el("span", { class: "muted", text: "outlined: each row's best match" })
  );
  const rows4 = () => [["", ...labels.map((l) => l.full)], ...sim.map((row, i) => [labels[i].full, ...row.map((x) => x.toFixed(6))])];
  return el("div", {}, scale2, table2, take(name, rows4));
}

// demo/web/src/short.ts
function short(t, n2 = 28) {
  const chars2 = typeof Intl !== "undefined" && Intl.Segmenter ? Array.from(new Intl.Segmenter(void 0, { granularity: "grapheme" }).segment(t), (g) => g.segment) : Array.from(t);
  return chars2.length > n2 ? chars2.slice(0, n2 - 1).join("") + "\u2026" : t;
}

// demo/web/src/vectors.ts
function cosine(a, b) {
  let d = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    d += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na === 0 || nb === 0 ? 0 : d / Math.sqrt(na * nb);
}
function matrix(vectors) {
  return vectors.map((a) => vectors.map((b) => cosine(a, b)));
}
function half(bits) {
  const s2 = bits & 32768 ? -1 : 1;
  const e = bits >> 10 & 31;
  const f = bits & 1023;
  if (e === 0) return s2 * f * 2 ** -24;
  if (e === 31) return f ? NaN : s2 * Infinity;
  return s2 * (1 + f / 1024) * 2 ** (e - 15);
}
function vectorsOf(reply, expectedRows) {
  const out = reply.outputs[0];
  const raw = reply.rawOutputContents[0];
  if (!out || !raw) throw new Error("the reply has no vectors");
  const [rows4, dim] = out.shape.map(Number);
  if (out.shape.length !== 2 || !Number.isSafeInteger(rows4) || !Number.isSafeInteger(dim) || rows4 <= 0 || dim <= 0) {
    throw new Error("Expected a matrix of vectors with a positive row count and width.");
  }
  if (expectedRows !== void 0 && rows4 !== expectedRows) throw new Error(`Expected ${expectedRows} ${expectedRows === 1 ? "row" : "rows"}, received ${rows4}.`);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const width = out.datatype === "FP32" ? 4 : out.datatype === "FP16" || out.datatype === "BF16" ? 2 : 0;
  if (!width) throw new Error(`vectors in ${out.datatype} are not shown`);
  if (raw.byteLength !== rows4 * dim * width) throw new Error(`${raw.byteLength} bytes for a ${rows4}x${dim} ${out.datatype} tensor`);
  const v = [];
  for (let r = 0; r < rows4; r++) {
    const row = [];
    for (let c = 0; c < dim; c++) {
      const at = (r * dim + c) * width;
      if (out.datatype === "FP32") row.push(dv.getFloat32(at, true));
      else if (out.datatype === "FP16") row.push(half(dv.getUint16(at, true)));
      else {
        const f = new DataView(new ArrayBuffer(4));
        f.setUint16(0, dv.getUint16(at, true), false);
        row.push(f.getFloat32(0, false));
      }
    }
    v.push(row);
  }
  return v;
}

// demo/web/src/tabs/embed.ts
var models = /* @__PURE__ */ new Map();
var listed = [];
function tier(meta) {
  const p = meta?.properties["session_info.precision"];
  return p ? after(p, "PRECISION_") : "?";
}
function facts(meta) {
  const p = meta.properties;
  const out = [];
  if (p["model_info.model_id"]) out.push(p["model_info.model_id"]);
  if (p["model_info.dim"]) out.push(`dim ${p["model_info.dim"]}`);
  if (p["session_info.compute_dtype"]) out.push(after(p["session_info.compute_dtype"], "DTYPE_"));
  const dev = [p["device_info.backend"], p["device_info.name"]].filter(Boolean).join(" ");
  if (dev) out.push(dev);
  return out.join(" \xB7 ");
}
async function loadMeta(name) {
  const m = models.get(name);
  try {
    m.meta = await inference.modelMetadata({ name });
    m.error = "";
  } catch (e) {
    m.meta = null;
    m.error = describe(e);
    m.checked = false;
  }
}
var PICKED = "embed-models";
function renderModels() {
  const box6 = $("embed-models");
  box6.replaceChildren();
  if (models.size === 0) {
    const down2 = reachable() === false;
    box6.append(el("p", { class: down2 ? "error empty" : "muted empty", text: down2 ? "The server is not reachable, so its embedding models cannot be listed." : "No embedding model is served: add a name below." }));
  }
  for (const [name, m] of models) {
    const cb = el("input", { type: "checkbox" });
    cb.checked = m.checked;
    cb.disabled = !m.meta;
    cb.addEventListener("change", () => {
      m.checked = cb.checked;
      remember(PICKED, [...models].filter(([, x]) => x.checked).map(([n2]) => n2).join("\n"));
    });
    box6.append(
      el(
        "label",
        { class: "model" },
        cb,
        el("span", {}, el("span", { class: "name", text: name }), m.meta ? el("span", { class: "tag", text: tier(m.meta) }) : null),
        el("span", { class: m.error ? "facts error" : "facts", text: m.meta ? facts(m.meta) : m.error })
      )
    );
  }
}
async function addModels(names2) {
  const fresh2 = names2.filter((n2) => !models.get(n2)?.meta);
  const kept3 = recallList(PICKED);
  for (const n2 of fresh2) models.set(n2, { meta: null, error: "", checked: kept3 ? kept3.includes(n2) : true });
  await Promise.all(fresh2.map(loadMeta));
  renderModels();
}
function norm(a) {
  return Math.sqrt(a.reduce((s2, x) => s2 + x * x, 0));
}
function param(p) {
  return create(InferParameterSchema, { parameterChoice: p });
}
function parameters() {
  const p = {};
  const role2 = document.getElementById("embed-role").value;
  if (role2) p.prompt_role = param({ case: "stringParam", value: role2 });
  const max = parseInt(input("embed-max").value, 10);
  if (max > 0) {
    p.max_tokens = param({ case: "int64Param", value: BigInt(max) });
    p.truncate = param({ case: "stringParam", value: "TRUNCATE_RIGHT" });
  }
  return p;
}
async function run2() {
  const texts2 = document.getElementById("embed-texts").value.split("\n").map((t) => t.trim()).filter((t) => t.length);
  const chosen = [...models].filter(([, m]) => m.checked && m.meta).map(([n2]) => n2);
  const err = $("embed-error");
  say(err, "");
  if (!texts2.length || !chosen.length) {
    say(err, !texts2.length ? "Enter at least one text." : "Pick at least one model.", "error");
    return;
  }
  const encoder = new TextEncoder();
  const results = [];
  for (const name of chosen) {
    const t0 = performance.now();
    const meta = models.get(name).meta;
    try {
      const reply = await inference.modelInfer({
        modelName: name,
        parameters: parameters(),
        inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts2.length)], contents: { bytesContents: texts2.map((t) => encoder.encode(t)) } }]
      });
      results.push({ name, meta, ms: performance.now() - t0, reply, vectors: vectorsOf(reply, texts2.length) });
    } catch (e) {
      results.push({ name, meta, ms: performance.now() - t0, error: describe(e) });
    }
  }
  render3(texts2, results);
}
function card(texts2, r) {
  const head2 = el("div", { class: "head" }, el("h3", {}, r.name, el("span", { class: "tag", text: tier(r.meta) })));
  if (!r.vectors || !r.reply) {
    return el("div", { class: "card" }, head2, el("p", { class: "error", text: r.error ?? "" }), stat(`${r.ms.toFixed(1)} ms`, "browser round trip"));
  }
  const v = r.vectors;
  const p = r.reply.parameters;
  const str2 = (k) => p[k]?.parameterChoice.case === "stringParam" ? String(p[k].parameterChoice.value) : "";
  const sim = simTable(texts2.map((t) => ({ short: short(t, 22), full: t })), matrix(v), `Cosine similarity ${r.name}`);
  const whole2 = () => [["text", "norm", ...v[0].map((_, d) => `d${d}`)], ...v.map((row, i) => [texts2[i], String(norm(row)), ...row.map(String)])];
  const previews = el(
    "table",
    {},
    el("tr", {}, el("th", { class: "text", text: "text" }), el("th", { text: "norm" }), el("th", { class: "text", text: "first values" })),
    v.map(
      (row, i) => el(
        "tr",
        {},
        el("td", { class: "text", title: texts2[i], text: `#${i + 1} ${short(texts2[i], 18)}` }),
        el("td", { text: norm(row).toFixed(4) }),
        el("td", {
          class: "vec",
          text: row.slice(0, 6).map((x) => (x < 0 ? "" : " ") + x.toFixed(4)).join(" ") + (row.length > 6 ? "  \u2026" : "")
        })
      )
    )
  );
  const device = [str2("backend"), str2("arch")].filter(Boolean).join(" ");
  return el(
    "div",
    { class: "card" },
    head2,
    el(
      "div",
      { class: "stats" },
      stat(String(v[0]?.length ?? 0), "dimensions"),
      stat(String(v.length), "texts"),
      stat(`${r.ms.toFixed(1)} ms`, "browser round trip"),
      device ? stat(device, "ran on") : null,
      str2("compute_dtype") ? stat(after(str2("compute_dtype"), "DTYPE_"), "computed in") : null
    ),
    el("h2", { text: "Cosine similarity" }),
    sim,
    el("details", {}, el("summary", { text: "Vectors" }), previews, take(`Vectors ${r.name}`, whole2))
  );
}
function comparison2(texts2, ok) {
  const sims = ok.map((r) => matrix(r.vectors));
  const all = sims.map((m) => range(m));
  const lo = Math.min(...all.map((r) => r[0]));
  const hi = Math.max(...all.map((r) => r[1]));
  const rows4 = [];
  let widest = 0;
  for (let i = 0; i < texts2.length; i++) {
    for (let j = i + 1; j < texts2.length; j++) {
      const vals = sims.map((m) => m[i][j]);
      const spread2 = Math.max(...vals) - Math.min(...vals);
      widest = Math.max(widest, spread2);
      rows4.push(
        el(
          "tr",
          {},
          el("td", { class: "text", title: `${texts2[i]}
${texts2[j]}`, text: `#${i + 1} \xB7 #${j + 1}` }),
          vals.map((x) => el("td", { class: "cell", style: shade(place(x, lo, hi)), text: x.toFixed(4) })),
          el("td", { text: spread2.toFixed(4) })
        )
      );
    }
  }
  const baseV = ok[0].vectors;
  const agree = ok.map((r) => {
    const v = r.vectors;
    if (v[0].length !== baseV[0].length) return "n/a";
    return Math.min(...v.map((row, i) => cosine(row, baseV[i]))).toFixed(6);
  });
  const pairs2 = () => {
    const out = [["text a", "text b", ...ok.map((r) => `${r.name} (${tier(r.meta)})`), "spread"]];
    for (let i = 0; i < texts2.length; i++) {
      for (let j = i + 1; j < texts2.length; j++) {
        const vals = sims.map((m) => m[i][j]);
        out.push([texts2[i], texts2[j], ...vals.map((x) => x.toFixed(6)), (Math.max(...vals) - Math.min(...vals)).toFixed(6)]);
      }
    }
    return out;
  };
  const tableEl = el(
    "table",
    { class: "sim cmp" },
    el("tr", {}, el("th", { class: "text", text: "pair" }), ok.map((r) => el("th", { text: `${r.name} (${tier(r.meta)})` })), el("th", { text: "spread" })),
    rows4,
    el("tr", {}, el("th", { class: "text wrap", text: `lowest cosine to ${ok[0].name}, same text` }), agree.map((a) => el("td", { text: a })), el("td", {}))
  );
  return el(
    "div",
    { class: "card" },
    el("h3", { text: "Side by side" }),
    el("p", {
      class: "muted",
      text: "Each pair of texts, scored by every model picked. The spread is how much the tiers disagree; the last row is how close each model's vector for a text is to the first model's."
    }),
    tableEl,
    take("Side by side", pairs2),
    widest === 0 ? el("p", { class: "note", text: "Every model gave the same numbers: on this device these tiers compute alike. A device that runs FASTEST in a narrower type shows the difference here." }) : null
  );
}
function render3(texts2, results) {
  const out = $("embed-results");
  out.replaceChildren();
  const ok = results.filter((r) => r.vectors);
  if (ok.length > 1 && texts2.length > 1) out.append(comparison2(texts2, ok));
  out.append(el("div", { class: "cards" }, results.map((r) => card(texts2, r))));
  reveal(out);
}
function init6() {
  $("embed-add").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const name = input("embed-add-name").value.trim();
    if (!name) return;
    void busy(submitter(ev), async () => {
      await addModels([name]);
      input("embed-add-name").value = "";
    });
  });
  onReset("embed", () => {
    forgetOwn(PICKED);
    for (const m of models.values()) m.checked = m.meta !== null;
    renderModels();
  });
  const go2 = $("embed-run");
  go2.addEventListener("click", () => void busy(go2, run2));
  onCapabilities((c) => {
    say($("embed-error"), "");
    const served2 = bundles(c, "TASK_EMBED");
    for (const n2 of listed) if (!served2.includes(n2)) models.delete(n2);
    listed = served2;
    void addModels(served2);
  });
  onReachable(renderModels);
  onCapabilitiesFailed((e) => {
    renderModels();
    if (reachable() === false) say($("embed-error"), "");
    else say($("embed-error"), explain(e));
  });
}

// demo/web/src/tabs/samples.ts
init_dom();
init_act();

// demo/web/src/samples.ts
async function asset(path3) {
  const response = await fetch("/samples/" + path3);
  if (!response.ok) throw new Error(`Could not load sample data (HTTP ${response.status}).`);
  return response;
}

// demo/web/src/tabs/samples.ts
async function init7() {
  const picker2 = $("sample-document");
  const button = $("sample-load");
  const field3 = $("analyze-text");
  const note5 = $("sample-note");
  try {
    const entries = await (await asset("catalog.json")).json();
    options(picker2, entries.map((s2) => s2.file), entries.map((s2) => s2.title), "No samples available");
    const length = $("sample-length");
    const lengths = () => {
      const chapter = entries[picker2.selectedIndex]?.chapter;
      options(
        length,
        chapter ? ["passage", "chapter", "full"] : ["passage", "full"],
        chapter ? ["Short passage", chapter.title, "Full text"] : ["Short passage", "Full text"]
      );
    };
    picker2.addEventListener("change", lengths);
    lengths();
    button.disabled = entries.length === 0;
    button.addEventListener("click", () => void busy(button, async () => {
      const sample = entries[picker2.selectedIndex];
      const selection = length.value;
      const original = field3.value;
      try {
        const text = await (await asset("texts/" + encodeURIComponent(sample.file))).text();
        if (picker2.value !== sample.file || length.value !== selection) {
          return say(note5, "The sample selection changed. Click Load sample to load your selection.");
        }
        if (field3.value !== original) return say(note5, "The document was edited while loading. Load the sample again to replace it.");
        const start3 = text.indexOf(sample.passage);
        if (start3 < 0) throw new Error("The passage could not be found in the sample.");
        const passage = text.slice(start3).split(/\r?\n\s*\r?\n/, 1)[0];
        let excerpt = selection === "full" ? text : passage;
        if (selection === "chapter" && sample.chapter) {
          const end = text.indexOf(sample.chapter.last, start3);
          if (end < 0) throw new Error("The chapter ending could not be found in the sample.");
          excerpt = text.slice(start3, end + sample.chapter.last.length);
        }
        field3.value = excerpt;
        field3.dispatchEvent(new Event("input", { bubbles: true }));
        say(note5, `${sample.title} \xB7 ${sample.author} \xB7 ${selection === "full" ? "Full text" : selection === "chapter" ? sample.chapter?.title : "Short passage"}`);
      } catch (e) {
        say(note5, String(e), "error");
      }
    }));
  } catch (e) {
    say(note5, String(e), "error");
  }
}

// demo/web/src/tabs/entities.ts
init_turbo_typed_annotations_pb();
init_dom();

// demo/web/src/learn/figures/constellation.ts
init_dom();

// demo/web/src/viz/entities.ts
function keyOf(m) {
  const name = (m.canonical || m.text).normalize("NFKC").toLocaleLowerCase().split(" ").filter((w) => w.length).join(" ");
  return `${m.kind}\0${name}`;
}
function gather(mentions) {
  const groups3 = /* @__PURE__ */ new Map();
  mentions.forEach((m, i) => groups3.set(keyOf(m), [...groups3.get(keyOf(m)) ?? [], i]));
  const ordered3 = [...groups3.values()].sort((a, b) => b.length - a.length || a[0] - b[0]);
  const of = new Array(mentions.length).fill(-1);
  const entities = ordered3.map((members2, e) => {
    for (const i of members2) of[i] = e;
    const first = mentions[members2[0]];
    const counts2 = /* @__PURE__ */ new Map();
    for (const i of members2) counts2.set(mentions[i].text, (counts2.get(mentions[i].text) ?? 0) + 1);
    const common = [...counts2].sort((a, b) => b[1] - a[1])[0][0];
    return { name: first.canonical || common, kind: first.kind, mentions: members2 };
  });
  return { entities, of };
}
function link(relations, of) {
  const edges = /* @__PURE__ */ new Map();
  for (const r of relations) {
    const from2 = of[r.subject];
    const to2 = of[r.object];
    if (from2 === void 0 || to2 === void 0 || from2 < 0 || to2 < 0 || from2 === to2) continue;
    const key4 = `${from2}\0${to2}\0${r.kind}`;
    const e = edges.get(key4);
    if (e) {
      e.support += 1;
      if (r.score !== void 0) e.score = Math.max(e.score ?? r.score, r.score);
    } else edges.set(key4, { from: from2, to: to2, kind: r.kind, support: 1, score: r.score });
  }
  return [...edges.values()];
}
function layout(n2, edges, w, h, pad = 40) {
  if (n2 === 0) return [];
  if (n2 === 1) return [[w / 2, h / 2]];
  const rx = w / 2 - pad;
  const ry = h / 2 - pad;
  const at = Array.from({ length: n2 }, (_, i) => [w / 2 + rx * Math.cos(2 * Math.PI * i / n2 - Math.PI / 2), h / 2 + ry * Math.sin(2 * Math.PI * i / n2 - Math.PI / 2)]);
  const ideal = 0.8 * Math.sqrt(rx * ry * 4 / n2);
  for (let step = 0; step < 200; step++) {
    const heat = (1 - step / 200) * ideal * 0.5;
    const move2 = at.map(() => [0, 0]);
    for (let i = 0; i < n2; i++) {
      for (let j = i + 1; j < n2; j++) {
        const dx = at[i][0] - at[j][0];
        const dy = at[i][1] - at[j][1];
        const d = Math.max(1, Math.hypot(dx, dy));
        const push = ideal * ideal / d;
        move2[i][0] += dx / d * push;
        move2[i][1] += dy / d * push;
        move2[j][0] -= dx / d * push;
        move2[j][1] -= dy / d * push;
      }
    }
    for (const e of edges) {
      const dx = at[e.from][0] - at[e.to][0];
      const dy = at[e.from][1] - at[e.to][1];
      const d = Math.max(1, Math.hypot(dx, dy));
      const pull = d * d / (ideal * 2.5);
      move2[e.from][0] -= dx / d * pull;
      move2[e.from][1] -= dy / d * pull;
      move2[e.to][0] += dx / d * pull;
      move2[e.to][1] += dy / d * pull;
    }
    for (let i = 0; i < n2; i++) {
      const cx = w / 2 - at[i][0];
      const cy = (h / 2 - at[i][1]) * (rx / ry);
      const far = Math.hypot(cx, cy);
      move2[i][0] += cx * far / (ideal * 6);
      move2[i][1] += cy * far / (ideal * 6);
      const d = Math.max(1e-9, Math.hypot(move2[i][0], move2[i][1]));
      const by = Math.min(d, heat);
      at[i][0] = Math.max(pad, Math.min(w - pad, at[i][0] + move2[i][0] / d * by));
      at[i][1] = Math.max(pad, Math.min(h - pad, at[i][1] + move2[i][1] / d * by));
    }
  }
  const gap = Math.min(64, ideal);
  for (let step = 0; step < 40; step++) {
    for (let i = 0; i < n2; i++) {
      for (let j = i + 1; j < n2; j++) {
        const dx = at[i][0] - at[j][0] || 0.5 - (i * 7 + j) % 2;
        const dy = at[i][1] - at[j][1] || 0.5 - (i + j * 3) % 2;
        const d = Math.hypot(dx, dy);
        if (d >= gap) continue;
        const by = (gap - d) / 2;
        at[i] = [Math.max(pad, Math.min(w - pad, at[i][0] + dx / d * by)), Math.max(pad, Math.min(h - pad, at[i][1] + dy / d * by))];
        at[j] = [Math.max(pad, Math.min(w - pad, at[j][0] - dx / d * by)), Math.max(pad, Math.min(h - pad, at[j][1] - dy / d * by))];
      }
    }
  }
  const linked = new Set(edges.flatMap(({ from: from2, to: to2 }) => [from2, to2]));
  const clearance = Math.min(52, gap);
  const clear = (x, y) => edges.every(({ from: from2, to: to2 }) => {
    const [a, b] = at[from2];
    const dx = at[to2][0] - a, dy = at[to2][1] - b;
    const t = Math.max(0, Math.min(1, ((x - a) * dx + (y - b) * dy) / Math.max(1, dx * dx + dy * dy)));
    return Math.hypot(x - a - t * dx, y - b - t * dy) >= clearance;
  });
  at.forEach(([x, y], i) => {
    if (linked.has(i) || clear(x, y)) return;
    for (const radius of [gap, gap * 1.5, gap * 2]) {
      for (let k = 0; k < 12; k++) {
        const a = x + radius * Math.cos(k * Math.PI / 6);
        const b = y + radius * Math.sin(k * Math.PI / 6);
        if (a < pad || a > w - pad || b < pad || b > h - pad) continue;
        if (at.every(([u, v], j) => j === i || Math.hypot(a - u, b - v) >= gap) && clear(a, b)) {
          at[i] = [a, b];
          return;
        }
      }
    }
  });
  return at;
}
function together(mentions, of, sentences) {
  const pairs2 = /* @__PURE__ */ new Map();
  for (const s2 of sentences) {
    const inside = [...new Set(mentions.flatMap((m, i) => m.start >= s2.start && m.end <= s2.end && of[i] >= 0 ? [of[i]] : []))].sort((a, b) => a - b);
    for (let i = 0; i < inside.length; i++) {
      for (let j = i + 1; j < inside.length; j++) {
        const key4 = `${inside[i]}\0${inside[j]}`;
        const p = pairs2.get(key4) ?? { from: inside[i], to: inside[j], count: 0 };
        p.count += 1;
        pairs2.set(key4, p);
      }
    }
  }
  return [...pairs2.values()];
}
function finest(spans) {
  return spans.filter((a) => a.end > a.start && !spans.some((b) => b !== a && b.end > b.start && b.start >= a.start && b.end <= a.end && (b.start !== a.start || b.end !== a.end))).filter((a, i, all) => all.findIndex((b) => b.start === a.start && b.end === a.end) === i).sort((a, b) => a.start - b.start);
}
function sentenceAt(text, spans, offset) {
  const s2 = spans.find((x) => offset >= x.start && offset < x.end);
  return s2 ? text.slice(s2.start, s2.end).trim() : text.slice(Math.max(0, offset - 60), offset + 60).trim();
}
function kindSlots(kinds2, cap) {
  const slots = /* @__PURE__ */ new Map();
  for (const k of kinds2) if (!slots.has(k)) slots.set(k, Math.min(slots.size, cap - 1));
  return slots;
}

// demo/web/src/viz/model.ts
function leaves(units) {
  if (!units.length) return [];
  const finest2 = Math.min(...units.map((u) => u.level));
  return units.filter((u) => u.level === finest2).sort((a, b) => a.start - b.start || a.end - b.end);
}
function regions(units, leafUnits) {
  if (!leafUnits.length) return [];
  const finest2 = leafUnits[0].level;
  const out = [];
  for (const u of units) {
    if (u.level === finest2) continue;
    const members2 = leafUnits.flatMap((l, i) => l.start >= u.start && l.end <= u.end && !l.empty ? [i] : []);
    if (members2.length >= 2 && members2.length < leafUnits.filter((l) => !l.empty).length) out.push({ unit: u, members: members2 });
  }
  return out.sort((a, b) => a.unit.start - b.unit.start);
}
function hull(pts) {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]).filter((q2, i, all) => i === 0 || q2[0] !== all[i - 1][0] || q2[1] !== all[i - 1][1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half2 = (src) => {
    const h = [];
    for (const q2 of src) {
      while (h.length >= 2 && cross(h[h.length - 2], h[h.length - 1], q2) <= 0) h.pop();
      h.push(q2);
    }
    h.pop();
    return h;
  };
  return [...half2(p), ...half2([...p].reverse())];
}
function scale(lo, hi, a, b) {
  return hi === lo ? () => (a + b) / 2 : (v) => a + (v - lo) / (hi - lo) * (b - a);
}
function spread(chunks) {
  const seen2 = /* @__PURE__ */ new Map();
  for (const c of chunks) for (const t of new Set(c.map((x) => x.term))) seen2.set(t, (seen2.get(t) ?? 0) + 1);
  return seen2;
}
function telling(here, there, listedIn, count4) {
  const rare = count4 > 1 ? Math.log(count4 / Math.max(1, listedIn)) : 1;
  return here * Math.log(here / there) * rare;
}
function distinctive(chunk, chunkTotal, doc2, docTotal, k, listed5 = /* @__PURE__ */ new Map(), count4 = 1) {
  if (!chunk.length || chunkTotal <= 0 || docTotal <= 0) return [];
  const shares = new Map(doc2.map((t) => [t.term, t.weight / docTotal]));
  const floor = doc2.length ? Math.min(...doc2.map((t) => t.weight / docTotal)) : 1;
  return chunk.map((t) => ({ term: t.term, score: telling(t.weight / chunkTotal, shares.get(t.term) ?? floor, listed5.get(t.term) ?? 1, count4) })).filter((t) => t.score > 0).sort((a, b) => b.score - a.score || (a.term < b.term ? -1 : 1)).slice(0, k).map((t) => t.term);
}
function riverTerms(doc2, docTotal, chunks, k, uneven) {
  let picked2;
  if (uneven) {
    const shares = new Map(doc2.map((t) => [t.term, t.weight / docTotal]));
    const listed5 = spread(chunks.map((c) => c.terms));
    const best2 = /* @__PURE__ */ new Map();
    for (const c of chunks) {
      for (const t of c.terms) {
        const there = shares.get(t.term);
        if (there === void 0 || c.total <= 0) continue;
        best2.set(t.term, Math.max(best2.get(t.term) ?? 0, telling(t.weight / c.total, there, listed5.get(t.term) ?? 1, chunks.length)));
      }
    }
    picked2 = [...best2].filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, k).map(([t]) => t);
  } else {
    picked2 = [...doc2].sort((a, b) => b.weight - a.weight).slice(0, k).map((t) => t.term);
  }
  const peak = (term) => {
    const w = chunks.map((c) => c.terms.find((t) => t.term === term)?.weight ?? 0);
    return w.indexOf(Math.max(...w));
  };
  return picked2.map((t, i) => ({ t, i, at: peak(t) })).sort((a, b) => a.at - b.at || a.i - b.i).map((x) => x.t);
}
function streams(weights) {
  const cols = weights[0]?.length ?? 0;
  const out = weights.map(() => ({ lo: new Array(cols).fill(0), hi: new Array(cols).fill(0) }));
  for (let c = 0; c < cols; c++) {
    let at = -weights.reduce((s2, w) => s2 + w[c], 0) / 2;
    weights.forEach((w, t) => {
      out[t].lo[c] = at;
      at += w[c];
      out[t].hi[c] = at;
    });
  }
  return out;
}
function pieces(text, chunks, marks2) {
  const clamp = (v) => Math.max(0, Math.min(text.length, v));
  const edges = /* @__PURE__ */ new Set([0, text.length]);
  for (const c of chunks) edges.add(clamp(c.start)).add(clamp(c.end));
  for (const [s2, e] of marks2) edges.add(clamp(s2)).add(clamp(e));
  const cuts = [...edges].sort((a, b) => a - b);
  const out = [];
  for (let i = 0; i + 1 < cuts.length; i++) {
    const [s2, e] = [cuts[i], cuts[i + 1]];
    if (e <= s2) continue;
    const chunk = chunks.findIndex((c) => s2 >= c.start && e <= c.end);
    out.push({ text: text.slice(s2, e), start: s2, chunk: chunk < 0 ? null : chunk, marked: marks2.some(([a, b]) => s2 >= a && e <= b) });
  }
  return out;
}
function aroundGap(text, gaps, i) {
  const at = gaps[i];
  const from2 = i > 0 ? gaps[i - 1] : 0;
  const to2 = i + 1 < gaps.length ? gaps[i + 1] : text.length;
  return [text.slice(from2, at).trim(), text.slice(at, to2).trim()];
}
function cutReason(code) {
  return ["document start", "sentence end", "section", "heading", "paragraph", "topic shift", "clause", "list item", "inside a sentence", "overlap"][code] ?? `reason ${code}`;
}

// demo/web/src/viz/svg.ts
var ns = null;
function namespace() {
  if (ns === null) {
    const t = document.createElement("template");
    t.innerHTML = "<svg></svg>";
    ns = t.content.firstElementChild.namespaceURI;
  }
  return ns;
}
function s(tag, attrs = {}, ...children) {
  const e = document.createElementNS(namespace(), tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== void 0) e.setAttribute(k, String(v));
  for (const c of children) if (c !== null) e.append(c);
  return e;
}
function figure(w, h, label) {
  return s("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label, class: "viz" });
}
function n(v) {
  return String(Math.round(v * 100) / 100);
}
function ordered(i, count4) {
  const share3 = count4 > 1 ? Math.round(100 * i / (count4 - 1)) : 50;
  return `color-mix(in oklab, var(--seq-from), var(--seq-to) ${share3}%)`;
}

// demo/web/src/learn/figures/constellation.ts
var W = 640;
var KINDS = 8;
function constellation(v, info, light, onLight) {
  const H3 = v.entities.length > 12 ? 420 : 320;
  const at = layout(v.entities.length, v.edges.length ? v.edges : v.pairs, W, H3, 46);
  const most = Math.max(...v.entities.map((e) => e.mentions.length));
  const size2 = (e) => 7 + 13 * Math.sqrt(e.mentions.length / most);
  const svg = figure(W, H3, `Entity graph: ${count(v.entities.length, "entity", "entities")}, ${count(v.edges.length, "relation")}`);
  svg.append(s("defs", {}, s("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, s("path", { d: "M0 0 L10 5 L0 10 Z", class: "arrow" }))));
  const most2 = Math.max(1, ...v.pairs.map((p) => p.count));
  const dotted = v.pairs.map((p) => {
    const l = s("line", { x1: n(at[p.from][0]), y1: n(at[p.from][1]), x2: n(at[p.to][0]), y2: n(at[p.to][1]), class: "together", "stroke-width": n(1 + 2 * p.count / most2) }, s("title", {}, `${v.entities[p.from].name} and ${v.entities[p.to].name}: together in ${count(p.count, "sentence")}`));
    svg.append(l);
    return l;
  });
  const pairKey = (e) => `${Math.min(e.from, e.to)}/${Math.max(e.from, e.to)}`;
  const totals = /* @__PURE__ */ new Map(), used = /* @__PURE__ */ new Map();
  for (const edge2 of v.edges) totals.set(pairKey(edge2), (totals.get(pairKey(edge2)) ?? 0) + 1);
  const lines2 = v.edges.map((e) => {
    const [ax, ay] = at[e.from];
    const [bx, by] = at[e.to];
    const d = Math.max(1, Math.hypot(bx - ax, by - ay));
    const [ra, rb] = [size2(v.entities[e.from]) + 2, size2(v.entities[e.to]) + 4];
    const key4 = pairKey(e), lane = used.get(key4) ?? 0;
    used.set(key4, lane + 1);
    const bend = (lane - ((totals.get(key4) ?? 1) - 1) / 2) * 46 * (e.from < e.to ? 1 : -1);
    const cx = (ax + bx) / 2 - (by - ay) / d * bend, cy = (ay + by) / 2 + (bx - ax) / d * bend;
    const da = Math.max(1, Math.hypot(cx - ax, cy - ay)), db = Math.max(1, Math.hypot(cx - bx, cy - by));
    const x1 = ax + (cx - ax) * ra / da, y1 = ay + (cy - ay) * ra / da;
    const x2 = bx + (cx - bx) * rb / db, y2 = by + (cy - by) * rb / db;
    const g = s(
      "g",
      { class: "edge" },
      s("path", { d: `M${n(x1)},${n(y1)} Q${n(cx)},${n(cy)} ${n(x2)},${n(y2)}`, "marker-end": "url(#arrow)" }),
      s("text", { x: n((x1 + 2 * cx + x2) / 4), y: n((y1 + 2 * cy + y2) / 4 - 4), class: "edge-name", "text-anchor": "middle" }, e.kind),
      s("title", {}, `${v.entities[e.from].name} ${e.kind} ${v.entities[e.to].name}${e.score === void 0 ? "" : `, score ${e.score.toFixed(3)}`}${e.support > 1 ? `, found ${e.support} times` : ""}`)
    );
    svg.append(g);
    return g;
  });
  const nodes = v.entities.map((e, i) => {
    const [x, y] = at[i];
    const r = size2(e);
    const g = s(
      "g",
      { class: "node", tabindex: 0, role: "button", "aria-label": `${e.name}, ${e.kind}, ${count(e.mentions.length, "mention")}` },
      s("circle", { cx: n(x), cy: n(y), r: n(Math.max(r, 16)), class: "hit" }),
      s("circle", { cx: n(x), cy: n(y), r: n(r), class: "mark", style: `fill: var(--m${v.slots.get(e.kind) ?? KINDS - 1})` }),
      s("text", { x: n(x), y: n(y + r + 13), class: "label", "text-anchor": "middle" }, short(e.name, 24))
    );
    g.addEventListener("mouseenter", () => light(i));
    g.addEventListener("focus", () => light(i));
    g.addEventListener("mouseleave", () => light(null));
    g.addEventListener("blur", () => light(null));
    svg.append(g);
    return g;
  });
  onLight((e) => {
    svg.classList.toggle("dim", e !== null);
    const near = new Set(e === null ? [] : [e]);
    lines2.forEach((l, k) => {
      const on = e !== null && (v.edges[k].from === e || v.edges[k].to === e);
      l.classList.toggle("lit", on);
      if (on) near.add(v.edges[k].from).add(v.edges[k].to);
    });
    dotted.forEach((l, k) => {
      const on = e !== null && (v.pairs[k].from === e || v.pairs[k].to === e);
      l.classList.toggle("lit", on);
      if (on) near.add(v.pairs[k].from).add(v.pairs[k].to);
    });
    nodes.forEach((g, i) => g.classList.toggle("lit", near.has(i)));
    if (e === null) return;
    const withThem = v.pairs.filter((x) => x.from === e || x.to === e).sort((a, b) => b.count - a.count).map((x) => v.entities[x.from === e ? x.to : x.from].name);
    const ent = v.entities[e];
    const told = v.edges.filter((x) => x.from === e || x.to === e).map((x) => `${v.entities[x.from].name} ${x.kind} ${v.entities[x.to].name}`);
    info.textContent = `${ent.name} (${ent.kind}), ${count(ent.mentions.length, "mention")}${told.length ? `: ${told.join("; ")}` : ""}${withThem.length ? `. In a sentence with ${withThem.join(", ")}` : ""}.`;
  });
  return el("div", { class: "scroll" }, svg);
}
function strips(v, info, light, onLight) {
  const GUTTER2 = 150;
  const ROW2 = 18;
  const top = v.chunks.length ? 26 : 8;
  const H3 = top + v.entities.length * ROW2 + 6;
  const x = scale(0, Math.max(1, v.text.length), GUTTER2, W - 12);
  const svg = figure(W, H3, `Mention strips for ${count(v.entities.length, "entity", "entities")}`);
  if (v.chunks.length) {
    svg.append(s("text", { x: GUTTER2 - 8, y: 17, class: "row-name", "text-anchor": "end" }, "chunks"));
    v.chunks.forEach((c, i) => svg.append(s("rect", { x: n(x(c.start) + 1), y: 6, width: n(Math.max(1, x(c.end) - x(c.start) - 2)), height: 12, rx: 3, class: "band plain" }, s("title", {}, `Chunk ${i + 1}`))));
  }
  const rows4 = v.entities.map((e, i) => {
    const y = top + i * ROW2;
    const g = s(
      "g",
      { class: "strip" },
      s("text", { x: GUTTER2 - 8, y: y + 12, class: "row-name", "text-anchor": "end" }, short(e.name, 22), s("title", {}, `${e.name} (${e.kind})`)),
      s("rect", { x: GUTTER2, y: y + 2, width: W - 12 - GUTTER2, height: ROW2 - 6, rx: 3, class: "barcode" })
    );
    for (const mi of e.mentions) {
      const m = v.mentions[mi];
      const mark = s("rect", { x: n(Math.min(x(m.start), W - 16)), y: y + 1, width: n(Math.max(4, x(m.end) - x(m.start))), height: ROW2 - 4, rx: 2, class: "mention", tabindex: 0, role: "button", "aria-label": `${e.name} at ${m.start}`, style: `fill: var(--m${v.slots.get(e.kind) ?? KINDS - 1})` });
      const show4 = () => {
        light(i);
        info.replaceChildren(el("b", { text: `${e.name} (${e.kind})` }), ` at ${m.start}: `, el("span", { class: "quote", text: short(sentenceAt(v.text, v.sentences, m.start), 200) }));
      };
      mark.addEventListener("mouseenter", show4);
      mark.addEventListener("focus", show4);
      mark.addEventListener("mouseleave", () => light(null));
      mark.addEventListener("blur", () => light(null));
      g.append(mark);
    }
    svg.append(g);
    return g;
  });
  onLight((e) => rows4.forEach((g, i) => g.classList.toggle("lit", i === e)));
  return el("div", { class: "scroll" }, svg);
}

// demo/web/src/tabs/entities.ts
init_rpc();
var MOST = 30;
var box3 = () => $("entities-out");
var picker = () => $("entities-layer");
var keyOf2 = (l) => `${l.id}#${l.instance}`;
var nameOf = (l) => `${l.id}${l.instance ? ` (${l.instance})` : ""}`;
var has = (l, kind) => l.status === 1 /* OK */ && l.annotations.some((a) => a.value.case === kind);
function indexesEntities(l, entities) {
  if (!l.indexesLayer.length) return entities.id === "turbo:entities" && !entities.instance;
  return l.indexesLayer.some((b) => b.layer === entities.id && b.instance === entities.instance);
}
function relationsOf(r, entities) {
  const out = [];
  for (const l of r.layers.filter((x) => has(x, "relation") && indexesEntities(x, entities))) {
    for (const a of l.annotations) if (a.value.case === "relation") out.push({ subject: a.value.value.subjectEntity, object: a.value.value.objectEntity, kind: a.value.value.kind, score: a.probability });
  }
  if (out.length) return out;
  for (const l of r.layers.filter((x) => has(x, "edge") && x.indexesLayer.length > 0 && indexesEntities(x, entities))) {
    for (const a of l.annotations) if (a.value.case === "edge") out.push({ subject: a.value.value.fromIndex, object: a.value.value.toIndex, kind: a.value.value.kind, score: a.value.value.score });
  }
  return out;
}
function show(r) {
  const ensemble = r.layers.some(isVoter);
  const layers = r.layers.filter((l) => has(l, "entity") || ensemble && l.id === "turbo:entities" && l.status === 1 /* OK */);
  const keep = picker().value;
  options(picker(), layers.map(keyOf2), layers.map((l) => `${isVoter(l) ? voterName(r, l) : ensemble && l.id === "turbo:entities" && !l.instance ? "turbo:entities \xB7 consensus" : nameOf(l)} ${l.annotations.length}`), "no entity layer");
  $("entities-pick").hidden = layers.length < 2;
  if (!layers.length) {
    return void box3().replaceChildren(el("p", { class: "muted", text: "No entities in this graph. Analyze with an open-span model and labels, or with a profile that has an entity step (default-v1 finds place names)." }));
  }
  const layer3 = layers.find((l) => keyOf2(l) === keep) ?? (ensemble ? layers.find((l) => l.id === "turbo:entities" && !l.instance) : void 0) ?? [...layers].sort((a, b) => b.annotations.length - a.annotations.length)[0];
  picker().value = keyOf2(layer3);
  const mentions = layer3.annotations.map((a) => {
    const start3 = a.spans[0]?.start ?? 0;
    const end = a.spans[a.spans.length - 1]?.end ?? start3;
    const e = a.value.case === "entity" ? a.value.value : null;
    return { start: start3, end, kind: e?.kind || "entity", canonical: e?.canonical ?? "", text: r.rawText.slice(start3, end) };
  });
  const all = gather(mentions);
  const edgesAll = link(relationsOf(r, layer3), all.of);
  const entities = all.entities.slice(0, MOST);
  const edges = edgesAll.filter((e) => e.from < MOST && e.to < MOST);
  const slots = kindSlots(all.entities.map((e) => e.kind), KINDS);
  const spansOf2 = (kind) => r.layers.filter((l) => has(l, kind)).flatMap((l) => l.annotations.flatMap((a) => a.spans.length ? [{ start: a.spans[0].start, end: a.spans[a.spans.length - 1].end }] : []));
  const sentences = spansOf2("sentence");
  const pairs2 = together(mentions, all.of, sentences).filter((p) => p.from < MOST && p.to < MOST);
  const seen2 = { entities, mentions, edges, pairs: pairs2, slots, text: r.rawText, sentences, chunks: finest(spansOf2("chunk")) };
  const listeners3 = [];
  const light = (e) => listeners3.forEach((l) => l(e));
  const onLight = (l) => void listeners3.push(l);
  const info = el("p", { class: "info", role: "status", text: "Point at an entity to see its relations, or at a mark to read its sentence." });
  const shownKinds = [...slots].filter(([, slot], i, list6) => list6.findIndex(([, x]) => x === slot) === i);
  const legend2 = el(
    "div",
    { class: "legend" },
    shownKinds.map(([kind, slot]) => el("span", { class: "swatch", style: `--mark: var(--m${slot})` }, el("i", {}), ` ${slot === KINDS - 1 && slots.size > KINDS ? "other kinds" : kind}`)),
    el("span", { class: "muted", text: "size: how often it is mentioned" }),
    edges.length ? el("span", { class: "swatch arrow-key" }, el("i", {}), " a relation, from subject to object") : null,
    pairs2.length ? el("span", { class: "swatch together-key" }, el("i", {}), " mentioned in the same sentence") : null
  );
  const relationLayer = r.layers.find((l) => l.id === "turbo:relations" && l.status === 1 /* OK */ && indexesEntities(l, layer3));
  const provenance2 = relationLayer && r.provenance.find((p) => p.layer === relationLayer.id && p.instance === relationLayer.instance);
  const model3 = provenance2 && r.models.find((m) => m.modelRef === provenance2.modelRef);
  const votes = comparison(r);
  box3().replaceChildren(
    el("p", { class: "muted", text: `${count(all.entities.length, "entity", "entities")} from ${count(mentions.length, "mention")} in ${nameOf(layer3)}${edgesAll.length ? `, ${count(edgesAll.length, "relation")}` : relationLayer ? ", 0 relations" : "; no relation layer indexes it, so there are no arrows (a relation model adds them)"}.${all.entities.length > MOST ? ` The ${MOST} most mentioned are drawn.` : ""}` }),
    ...model3?.bundle ? [el("p", { id: "entities-relation-model", class: "muted", text: `Relation model: ${model3.bundle.id}${model3.execution?.device ? " \xB7 " + model3.execution.device + " encoder" : ""}` })] : [],
    el("h3", { text: "Entity constellation" }),
    el("div", { class: "figure" }, constellation(seen2, info, light, onLight), legend2),
    ...votes ? [votes] : [],
    el("h3", { text: "Mention strips" }),
    el("div", { class: "figure" }, strips(seen2, info, light, onLight), info),
    el(
      "details",
      { class: "tables" },
      el("summary", { text: "As tables" }),
      table(["entity", "kind", "mentions", "at"], all.entities.map((e) => [e.name, e.kind, String(e.mentions.length), e.mentions.map((i) => String(mentions[i].start)).join(", ")])),
      take("Entities", () => [["entity", "kind", "mentions", "starts"], ...all.entities.map((e) => [e.name, e.kind, String(e.mentions.length), e.mentions.map((i) => String(mentions[i].start)).join(" ")])]),
      edgesAll.length ? table(["subject", "relation", "object", "score", "found"], edgesAll.map((e) => [all.entities[e.from].name, e.kind, all.entities[e.to].name, e.score === void 0 ? "" : e.score.toFixed(3), String(e.support)])) : ""
    )
  );
}
var last2 = null;
var freshRender3 = latest();
async function render4() {
  const mine = freshRender3();
  const d = doc();
  last2 = null;
  $("entities-pick").hidden = true;
  if (!d) return void box3().replaceChildren(el("p", { class: "muted", text: "Analyze a document or open a saved graph to see its entities." }));
  box3().replaceChildren(el("p", { class: "muted", text: "Reading the document graph\u2026" }));
  try {
    const r = await analysis.inspectDocumentGraph({ docId: "page", graph: d.graph, view: 0, offsets: 1 /* UTF16 */ });
    if (!mine()) return;
    last2 = r;
    show(last2);
  } catch (e) {
    if (!mine()) return;
    last2 = null;
    rendered = void 0;
    box3().replaceChildren(failed(explain(e)));
  }
}
var rendered;
function refresh2() {
  const visible = $("entity-views").parentElement?.id === "relationships-slot" || $("analyze-entities").open;
  if (visible && rendered !== doc()) {
    rendered = doc();
    void render4();
  }
}
function place2(dedicated) {
  const dest = $(dedicated ? "relationships-slot" : "analyze-entities-slot");
  const view = $("entity-views");
  if (view.parentElement !== dest) dest.append(view);
  refresh2();
}
function init8() {
  $("analyze-entities").addEventListener("toggle", refresh2);
  onDoc(refresh2);
  picker().addEventListener("change", () => last2 && show(last2));
}

// demo/web/src/about.ts
var WHERE = "Load a bundle on the Server tab, or install a model on the Models tab.";
function needs(tab, tasks) {
  const has2 = (t) => tasks.includes(t);
  if (tab === "embed" && !has2("TASK_EMBED")) return `Needs: an embedding model. The server serves none. ${WHERE}`;
  if (tab === "semantic" && !has2("TASK_EMBED") && !has2("TASK_RERANK") && !has2("TASK_EXTRACTIVE_QA")) {
    return `Needs: an embedding model, a reranker or a QA model. The server serves none. ${WHERE}`;
  }
  if (tab === "search" && !has2("TASK_EMBED")) return `Needs: an embedding model to create an index. The server serves none. ${WHERE}`;
  return "";
}
var HINTED = ["embed", "semantic", "search"];

// demo/web/src/tabs/hints.ts
init_dom();
function init9() {
  const show4 = (tasks) => {
    for (const tab of HINTED) {
      const line2 = $(`needs-${tab}`);
      const text = tasks ? needs(tab, tasks) : "";
      line2.textContent = text;
      line2.hidden = text === "";
    }
  };
  onCapabilities((c) => show4(c.bundles.map((b) => b.task)));
  onReachable((up) => {
    if (!up) show4(null);
  });
}

// demo/web/src/tabs/models.ts
init_turbo_training_pb();

// demo/web/src/catalogfilter.ts
var PURPOSES = {
  COMPONENT_DENSE_ENCODER: "Embeds text for semantic search",
  COMPONENT_SPARSE_ENCODER: "Sparse embeddings for term-weighted search",
  COMPONENT_LATE_INTERACTION_ENCODER: "Per-token embeddings for late-interaction search",
  COMPONENT_ENTITY_EXTRACTOR: "Finds named entities",
  COMPONENT_SCHEMA_EXTRACTOR: "Extracts the fields of a schema",
  COMPONENT_RELATION_EXTRACTOR: "Finds relations between entities",
  COMPONENT_ZERO_SHOT_CATEGORIZER: "Classifies text into labels given at request time",
  COMPONENT_EXTRACTIVE_QA: "Answers questions from a passage",
  COMPONENT_SENTENCE_DETECTOR: "Splits text into sentences",
  COMPONENT_ASPECT_SENTIMENT: "Sentiment by aspect",
  COMPONENT_DOCUMENT_CATEGORIZER: "Classifies documents",
  COMPONENT_POS: "Tags parts of speech",
  COMPONENT_COREFERENCE_RESOLVER: "Links mentions of the same thing"
};
var KIND_PURPOSES = {
  KIND_DATASET: "Data to train and evaluate with",
  KIND_LEXICON: "Word list",
  KIND_MODEL: "Model files",
  KIND_HEAD: "Head on a shared encoder"
};
function purpose(e) {
  const c = e.component ?? "";
  if (c) return PURPOSES[c] ?? sentence3(plain2(c, "COMPONENT_"));
  return KIND_PURPOSES[e.kind] ?? sentence3(kindName(e.kind));
}
function sentence3(text) {
  const first = [...text][0] ?? "";
  return first.toUpperCase() + text.slice(first.length);
}
function kindName(kind) {
  const name = kind.startsWith("KIND_") ? kind.slice(5) : kind;
  return name.toLowerCase().split("_").join(" ");
}
function plain2(value, prefix2) {
  const name = value.startsWith(prefix2) ? value.slice(prefix2.length) : value;
  return name.toLowerCase().split("_").join(" ");
}
function fold(text) {
  const cased = text.toLowerCase().toUpperCase().toLowerCase();
  return cased.split("i\u0307").join("i").split("\u03C2").join("\u03C3");
}
function space(ch) {
  return ch.trim() === "" || ch === "\x85";
}
function words(text) {
  const out = [];
  let word = "";
  for (const ch of text) {
    if (!space(ch)) {
      word += ch;
      continue;
    }
    if (word) out.push(fold(word));
    word = "";
  }
  if (word) out.push(fold(word));
  return out;
}
function matches(e, kind, text) {
  if (kind && e.kind !== kind) return false;
  const hay = fold(`${e.id} ${kindName(e.kind)} ${e.kind} ${purpose(e)} ${e.language} ${e.licence}`);
  return words(text).every((w) => hay.includes(w));
}
function kinds(entries) {
  const count4 = /* @__PURE__ */ new Map();
  for (const e of entries) count4.set(e.kind, (count4.get(e.kind) ?? 0) + 1);
  return [...count4];
}

// demo/web/src/tabs/models.ts
init_act();
init_dom();
init_permit();
init_rpc();
init_licences();

// demo/web/src/tabs/download.ts
init_rpc();
init_sha256();
init_dom();

// demo/web/src/modelfile.ts
function nc(licence) {
  return /^CC-BY-NC(-|$)/.test(licence);
}
function nonCommercial(e) {
  return nc(e.licence) || e.trainedOn.some((s2) => nc(s2.licence));
}
function mismatch(f, got, sha256) {
  if (BigInt(got) !== f.size) return `${f.path}: ${got} bytes arrived, the catalog lists ${f.size}`;
  if (sha256 !== f.sha256) return `${f.path}: the bytes have SHA-256 ${sha256}, the catalog lists ${f.sha256}`;
  return "";
}

// demo/web/src/tabs/download.ts
async function download2(e, f, status3, signal) {
  const parts = [];
  const hash = new Sha256();
  let got = 0;
  for await (const m of catalog.readModelFile({ artifactId: e.id, path: f.path, sha256: f.sha256 }, { signal })) {
    if (m.frame.case !== "data") continue;
    const bytes4 = new Uint8Array(m.frame.value);
    parts.push(bytes4);
    hash.update(bytes4);
    got += bytes4.length;
    status3.textContent = `${e.id}/${f.path}: ${size(got)} of ${size(f.size)}`;
  }
  const wrong = mismatch(f, got, hash.hex());
  if (wrong) throw new Error(wrong);
  const url = URL.createObjectURL(new Blob(parts, { type: "application/octet-stream" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = f.path.split("/").pop() ?? f.path;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 6e4);
  status3.textContent = `${e.id}/${f.path}: ${size(f.size)}, SHA-256 checked, saved.`;
}

// demo/web/src/tabs/sources.ts
init_turbo_training_pb();
init_permit();
init_act();
init_dom();
init_rpc();

// demo/web/src/sourcetext.ts
init_turbo_training_pb();
function signInText(s2) {
  if (s2 === 2 /* GOOGLE */) return "Google sign-in";
  if (s2 === 3 /* API_KEY */) return "API key";
  if (s2 === 4 /* S3_KEYS */) return "S3 keys";
  if (s2 === 1 /* ENVIRONMENT */) return "the server's own";
  return "";
}
function s3KeysOf(f) {
  const k = {
    accessKeyId: f.accessKeyId.trim(),
    secretAccessKey: f.secretAccessKey.trim(),
    region: f.region.trim(),
    endpoint: f.endpoint.trim()
  };
  return k.accessKeyId || k.secretAccessKey ? k : void 0;
}
function readOnly(r) {
  if (!r.user) return "read-only: the demo was started without --user";
  if (!r.admin) return "read-only: the server was started without --admin or --zoo";
  return "";
}
function redirected(search2) {
  const q2 = new URLSearchParams(search2);
  const state = q2.get("state") ?? "";
  if (!state) return null;
  return { code: q2.get("code") ?? "", state, error: q2.get("error") ?? "" };
}

// demo/web/src/tabs/sources.ts
var note2 = () => $("sources-note");
var saidWhy = "";
function sourcesTable(r, changed2) {
  const why = readOnly(r);
  if (!r.user) return el("p", { class: "muted", text: why });
  if (!r.sources.length) return el("p", { class: "muted", text: `${r.user} has no sources: installs read the catalog's own.` });
  return table(
    ["name", "address", "signs in with", ""],
    r.sources.map((s2) => {
      let control = "";
      if (!why) {
        control = confirmed("Remove", `Remove ${s2.name}?`, async () => {
          const gone = await catalog.removeModelSource({ name: s2.name });
          await changed2();
          say(note2(), gone.wasRegistered ? `Removed ${s2.name}.` : `${s2.name} was not registered.`);
        }, off(TurboCatalogService.method.removeModelSource));
      }
      return [s2.name, el("code", { text: s2.address }), signInText(s2.signIn), control];
    })
  );
}
async function act(change, after2) {
  try {
    say(note2(), "working", "busy");
    const done = await change();
    await after2();
    say(note2(), done);
  } catch (e) {
    say(note2(), explain(e));
  }
}
var freshLoad = latest();
async function load() {
  const mine = freshLoad();
  try {
    const r = await catalog.listModelSources({});
    if (!mine()) return;
    $("sources-list").replaceChildren(sourcesTable(r, load));
    const why = readOnly(r);
    $("sources-form").hidden = why !== "";
    $("sources-drive").hidden = why !== "" || !r.driveSignIn;
    if (why) say(note2(), why);
    else if (saidWhy && note2().textContent === saidWhy) say(note2(), "");
    saidWhy = why;
  } catch (e) {
    if (!mine()) return;
    $("sources-list").replaceChildren(reachable() === false ? el("p", { class: "error", text: "The server is not reachable, so the sources cannot be listed." }) : failed(explain(e)));
    say(note2(), "");
  }
}
function add(ev) {
  ev.preventDefault();
  const name = input("sources-name").value.trim();
  const address3 = input("sources-address").value.trim();
  const apiKey = input("sources-key").value.trim();
  const s3Keys = s3KeysOf({
    accessKeyId: input("sources-s3-key-id").value,
    secretAccessKey: input("sources-s3-secret").value,
    region: input("sources-s3-region").value,
    endpoint: input("sources-s3-endpoint").value
  });
  const register = async () => {
    const r = await catalog.registerModelSource({ name, address: address3, apiKey, s3Keys });
    input("sources-key").value = "";
    input("sources-s3-key-id").value = "";
    input("sources-s3-secret").value = "";
    return `Registered ${r.source?.name ?? name}.`;
  };
  void busy(submitter(ev), () => act(register, load));
}
function connect() {
  const name = input("sources-drive-name").value.trim() || "Google Drive";
  const folder = input("sources-drive-folder").value.trim() || "root";
  const address3 = folder.startsWith("gdrive://") ? folder : `gdrive://${folder}`;
  return act(async () => {
    const r = await catalog.startDriveSignIn({ name, address: address3 });
    location.assign(r.authorizeUrl);
    return "Opening Google sign-in.";
  }, async () => void 0);
}
async function finish(back) {
  history.replaceState(null, "", `${location.pathname}#models`);
  if (back.error) {
    await load();
    say(note2(), `Google sign-in was not completed: ${back.error}`, "error");
    return;
  }
  await act(async () => {
    const r = await catalog.finishDriveSignIn({ state: back.state, code: back.code });
    return `Signed in: ${r.source?.name ?? "the Drive"} is registered.`;
  }, load);
}
function init10() {
  $("sources-form").addEventListener("submit", add);
  lock($("sources-form"), TurboCatalogService.method.registerModelSource);
  lock($("sources-drive"), TurboCatalogService.method.startDriveSignIn);
  const drive = $("sources-connect");
  drive.addEventListener("click", () => void busy(drive, connect));
  const again = $("sources-refresh");
  again.addEventListener("click", () => void busy(again, load));
  const back = redirected(location.search);
  let pending = back;
  let finishing = false;
  onServed(() => {
    if (pending) {
      const b = pending;
      pending = null;
      finishing = true;
      void finish(b).finally(() => finishing = false);
    } else if (!finishing) void load();
  });
  onChange(() => {
    if (!pending && !finishing) void load();
  });
  return back !== null;
}

// demo/web/src/tabs/models.ts
var installing = null;
var saving = null;
var trainingRun = null;
var filterKind = "";
var filterText = "";
var note3 = () => $("models-note");
function bar(done, total) {
  const p = el("progress", { max: String(Math.max(1, total)) });
  p.value = Math.min(done, Math.max(1, total));
  return p;
}
async function act2(change) {
  try {
    const done = await change();
    await loadCatalog();
    say(note3(), done);
  } catch (e) {
    say(note3(), explain(e));
  }
}
function entryRow(e, w) {
  const terms = e.missingTerms.map((t) => termsBlock(e, t, w, (t2) => act2(() => accept(e, t2))));
  let install = "";
  if (w.canChange) {
    const b = el("button", { type: "button", class: e.missingTerms.length ? "" : "primary", text: e.installed ? "Reinstall" : "Install" });
    const why = off(TurboCatalogService.method.installModel);
    b.disabled = e.missingTerms.length > 0 || why !== "";
    b.title = e.missingTerms.length > 0 ? "Accept the licence terms first" : why;
    b.addEventListener("click", () => void busy(b, () => installModel(e)));
    install = b;
  }
  const licence = el("span", { class: "licence", text: e.licence }, nonCommercial(e) ? el("strong", { class: "error", text: " Non-commercial use only" }) : null);
  return el(
    "div",
    { class: "entry" },
    el("div", { class: "id", text: e.id }),
    el("div", { class: "purpose", text: purpose(e) }),
    el(
      "div",
      { class: "facts" },
      el("span", { class: "tag kind", text: kindName(e.kind) }),
      e.language ? el("span", { class: "tag", title: "language", text: e.language }) : null,
      e.installed ? el("span", { class: "tag installed", text: "installed" }) : null
    ),
    el("div", { class: "facts" }, licence, el("span", { class: "muted", text: size(e.totalBytes) })),
    el("div", { class: "acts" }, install, saveButtons(e, w), terms)
  );
}
function catalogTable(entries, w) {
  if (!entries.length) return el("p", { class: "muted", text: "The catalog lists nothing." });
  const rows4 = entries.map((e) => entryRow(e, w));
  const list6 = el("div", { class: "catalog" }, rows4);
  const count4 = el("span", { class: "muted", id: "models-count", role: "status" });
  const box6 = el("input", { id: "models-filter", type: "search", placeholder: "filter by name, purpose, kind, language or licence", autocomplete: "off", "aria-label": "Filter the catalog" });
  box6.value = filterText;
  if (filterKind && !entries.some((e) => e.kind === filterKind)) filterKind = "";
  const chips2 = [["", "all", entries.length], ...kinds(entries).map(([k, n2]) => [k, kindName(k), n2])].map(([k, name, n2]) => {
    const chip = el("button", { type: "button", class: "chip", "data-kind": k, text: `${name} ${n2}` });
    chip.addEventListener("click", () => {
      filterKind = k;
      apply2();
    });
    return [k, chip];
  });
  const none = el("p", { class: "muted", text: "No entry matches.", hidden: "" });
  function apply2() {
    let shown3 = 0;
    entries.forEach((e, i) => {
      const on = matches(e, filterKind, filterText);
      rows4[i].hidden = !on;
      if (on) shown3++;
    });
    for (const [k, chip] of chips2) {
      chip.classList.toggle("on", k === filterKind);
      chip.setAttribute("aria-pressed", String(k === filterKind));
    }
    count4.textContent = shown3 === entries.length ? `${entries.length} entries` : `${shown3} of ${entries.length} entries`;
    list6.hidden = shown3 === 0;
    none.hidden = shown3 !== 0;
  }
  box6.addEventListener("input", () => {
    filterText = box6.value;
    apply2();
  });
  apply2();
  return el("div", {}, el("div", { class: "row filter" }, box6, count4), el("div", { class: "chips" }, chips2.map(([, c]) => c)), list6, none);
}
function saveButtons(e, w) {
  if (!w.user || e.missingTerms.length > 0) return null;
  if (!e.files.length) return null;
  return el(
    "details",
    { class: "files" },
    el("summary", { text: e.files.length === 1 ? "1 file" : `${e.files.length} files` }),
    e.files.map((f) => {
      const b = el("button", { type: "button", text: `Save ${f.path}`, title: size(f.size) });
      b.addEventListener("click", () => void busy(b, () => saveFile(e, f)));
      return b;
    })
  );
}
async function saveFile(e, f) {
  saving?.abort();
  const ac = new AbortController();
  saving = ac;
  const status3 = el("p", { class: "muted", text: `Reading ${e.id}/${f.path}\u2026` });
  $("models-install").replaceChildren(el("h3", { text: `Save ${e.id}/${f.path}` }), status3);
  try {
    await download2(e, f, status3, ac.signal);
  } catch (err) {
    status3.className = "error";
    status3.textContent = describe(err);
  } finally {
    if (saving === ac) saving = null;
  }
}
var freshCatalog = latest();
async function loadCatalog() {
  const mine = freshCatalog();
  const box6 = $("models-catalog");
  say(note3(), "Reading the catalog\u2026", "busy");
  try {
    const [cat, installed, acc] = await Promise.all([catalog.listModelCatalog({}), catalog.listInstalledModels({}), catalog.listLicenceAcceptances({})]);
    if (!mine()) return;
    const w = who(acc);
    box6.replaceChildren(
      el("h3", { text: "Installed" }),
      table(["id", "version", "files", "size", "directory"], installed.models.map((m) => [m.id, m.version, String(m.files.length), size(m.totalBytes), m.dir]), "", "Nothing is installed."),
      el("h3", { text: "Accepted terms" }),
      acceptedTable(acc, w, async (t) => {
        const done = await revoke(t);
        await loadCatalog();
        say(note3(), done);
      }),
      el("h3", { text: "Catalog" }),
      el("p", { class: "muted", text: w.user ? `Licence terms still to accept are those for ${w.user}; read them before accepting.${w.why ? ` (${w.why})` : ""}` : w.why }),
      catalogTable(cat.entries, w)
    );
    say(note3(), "");
  } catch (e) {
    if (!mine()) return;
    if (reachable() === false) say(note3(), "The server is not reachable, so its catalog cannot be read.", "error");
    else say(note3(), explain(e));
  }
}
async function installModel(e) {
  installing?.abort();
  const ac = new AbortController();
  installing = ac;
  const log = $("models-install");
  const status3 = el("p", { class: "muted", text: `Installing ${e.id}\u2026` });
  const progress = bar(0, 1);
  log.replaceChildren(el("h3", { text: `Install ${e.id}` }), progress, status3);
  try {
    for await (const u of catalog.installModel({ artifactId: e.id }, { signal: ac.signal })) {
      if (u.update.case === "progress") {
        const p = u.update.value;
        progress.max = Math.max(1, p.fileCount);
        progress.value = p.stage === 4 /* VERIFIED */ ? p.fileIndex + 1 : p.fileIndex;
        status3.textContent = `${InstallStage[p.stage]}: file ${p.fileIndex + 1} of ${p.fileCount} ${p.path} (${size(p.bytes)})`;
      } else if (u.update.case === "installed") {
        const m = u.update.value;
        progress.value = progress.max;
        status3.textContent = `Installed ${m.id} ${m.version}: ${m.files.length} files, ${size(m.totalBytes)} in ${m.dir}.`;
      }
    }
    await loadCatalog();
  } catch (err) {
    status3.className = "error";
    status3.textContent = describe(err);
  } finally {
    if (installing === ac) installing = null;
  }
}
var freshTraining = latest();
async function loadTraining() {
  const mine = freshTraining();
  const box6 = $("models-static");
  try {
    const t = await training.listTeachers({});
    if (!mine()) return;
    options($("train-teacher"), t.teachers.map((x) => x.name), t.teachers.map((x) => `${x.name} (hidden ${x.hidden}, ${x.vocabSize} words)`), "no teacher is served");
    let made;
    try {
      const s2 = await training.listStaticModels({});
      if (!mine()) return;
      made = table(
        ["name", "dims", "words", "learned", "dtype", "teacher", "quality", "served", ""],
        s2.models.map((m) => [
          m.name,
          String(m.dims),
          String(m.vocabSize),
          String(m.learnedTerms),
          m.dtype,
          m.teacher?.modelId ?? "",
          m.quality ? `top-1 ${m.quality.staticTop1.toFixed(3)} of ${m.quality.baseTop1.toFixed(3)}, rho ${m.quality.similaritySpearman.toFixed(3)}` : "",
          m.served ? "yes" : m.problem,
          deleteButton(m.name)
        ])
      );
    } catch (e) {
      if (!mine()) return;
      made = reachable() === false ? el("p", { class: "error", text: "The server is not reachable, so its static models cannot be listed." }) : failed(explain(e));
    }
    box6.replaceChildren(el("h3", { text: "Teachers" }), table(["name", "model", "hidden", "words"], t.teachers.map((x) => [x.name, `${x.modelId}@${x.revision}`, String(x.hidden), String(x.vocabSize)])), el("h3", { text: "Static models" }), made);
  } catch (e) {
    if (!mine()) return;
    const down2 = reachable() === false;
    options($("train-teacher"), [], void 0, down2 ? "the server is not reachable" : "the teachers could not be listed");
    box6.replaceChildren(down2 ? el("p", { class: "error", text: "The server is not reachable, so its teachers and static models cannot be listed." }) : failed(explain(e)));
  }
}
function deleteButton(name) {
  return confirmed("Delete", `Delete ${name}?`, async () => {
    await training.deleteStaticModel({ name });
    await Promise.all([loadTraining(), refresh()]);
  }, off(TurboTrainingService.method.deleteStaticModel));
}
async function train(ev) {
  ev.preventDefault();
  await busy(submitter(ev), async () => {
    stopTraining();
    const ac = new AbortController();
    trainingRun = ac;
    const steps2 = $("train-steps");
    const progress = bar(0, 1);
    steps2.replaceChildren();
    $("train-progress").replaceChildren(progress);
    say($("train-note"), "Training\u2026", "busy");
    const t0 = performance.now();
    let last4 = -1;
    try {
      const req = {
        name: input("train-name").value.trim(),
        teacher: $("train-teacher").value,
        pcaDims: parseInt(input("train-dims").value, 10) || 0,
        dtype: $("train-dtype").value === "F16" ? 2 /* F16 */ : 1 /* F32 */,
        vocabularyArtifactId: input("train-vocabulary").value.trim(),
        terms: $("train-terms").value.split("\n").map((t) => t.trim()).filter((t) => t.length)
      };
      for await (const u of training.trainStaticModel(req, { signal: ac.signal })) {
        const ms = `${((performance.now() - t0) / 1e3).toFixed(1)} s`;
        if (u.update.case === "progress") {
          const p = u.update.value;
          progress.max = Math.max(1, Number(p.totalItems));
          progress.value = Number(p.completedItems);
          const facts2 = [
            p.totalItems ? `${p.completedItems} of ${p.totalItems}` : "",
            p.addedTerms || p.refusedTerms ? `${p.addedTerms} terms added, ${p.refusedTerms} refused` : "",
            p.explainedVariance ? `explained variance ${(p.explainedVariance * 100).toFixed(1)}%` : "",
            p.quality ? `top-1 ${p.quality.staticTop1.toFixed(3)} (teacher ${p.quality.baseTop1.toFixed(3)}), rho ${p.quality.similaritySpearman.toFixed(3)}` : ""
          ].filter(Boolean);
          const line2 = el("li", {}, el("span", { class: "badge", text: ms }), ` ${TrainStage[p.stage]}${facts2.length ? `: ${facts2.join(", ")}` : ""}`);
          if (p.stage === last4 && steps2.lastElementChild) steps2.lastElementChild.replaceWith(line2);
          else steps2.append(line2);
          last4 = p.stage;
        } else if (u.update.case === "trained") {
          const t = u.update.value;
          progress.value = progress.max;
          const refused3 = t.refusedTerms.map((r) => `${r.term} (${r.reason})`).join(", ");
          steps2.append(el("li", {}, el("span", { class: "badge", text: ms }), ` trained ${t.model?.name ?? ""}: ${t.model?.dims ?? 0} dims, ${t.model?.vocabSize ?? 0} words${t.addedTerms.length ? `, added ${t.addedTerms.join(" ")}` : ""}${refused3 ? `; refused ${refused3}` : ""}`));
        }
      }
      await Promise.all([loadTraining(), refresh()]);
      say($("train-note"), "");
    } catch (e) {
      say($("train-note"), explain(e));
    } finally {
      if (trainingRun === ac) trainingRun = null;
    }
  }, $("train-stop"));
}
function stopTraining() {
  trainingRun?.abort();
  trainingRun = null;
}
function stop3() {
  installing?.abort();
  installing = null;
  saving?.abort();
  saving = null;
  stopTraining();
}
function init11() {
  const read = $("models-catalog-load");
  read.addEventListener("click", () => void busy(read, loadCatalog));
  $("train-form").addEventListener("submit", train);
  lock($("train-form"), TurboTrainingService.method.trainStaticModel);
  $("train-stop").addEventListener("click", stopTraining);
  const again = $("train-refresh");
  again.addEventListener("click", () => void busy(again, loadTraining));
  let reading4 = false;
  let more = false;
  const teachers = () => {
    if (reading4) return void (more = true);
    reading4 = true;
    void loadTraining().finally(() => {
      reading4 = false;
      if (more) {
        more = false;
        teachers();
      }
    });
  };
  onServed(teachers);
  onCapabilities(teachers);
  onChange(() => {
    teachers();
    if ($("models-catalog").childElementCount) void loadCatalog();
  });
  init10();
}

// demo/web/src/tabs/projection.ts
init_turbo_typed_annotations_pb();
init_act();
init_dom();
init_rpc();

// demo/web/src/viz/link.ts
function linker() {
  const focus = { chunk: null, term: null };
  const listeners3 = [];
  const tell = () => listeners3.forEach((l) => l(focus));
  return {
    on(l) {
      listeners3.push(l);
      l(focus);
    },
    chunk(i) {
      if (focus.chunk === i) return;
      focus.chunk = i;
      tell();
    },
    term(t) {
      if (focus.term === t) return;
      focus.term = t;
      tell();
    }
  };
}

// demo/web/src/viz/matrix.ts
function cosineAt(upper, n2, a, b) {
  if (a === b) return 1;
  const [i, j] = a < b ? [a, b] : [b, a];
  return upper[i * (2 * n2 - i - 1) / 2 + (j - i - 1)];
}
function extent(values) {
  if (!values.length) return [0, 1];
  let lo = values[0];
  let hi = values[0];
  for (const v of values) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return [lo, hi];
}
function share(v, lo, hi) {
  if (hi === lo) return 0.5;
  return Math.min(1, Math.max(0, (v - lo) / (hi - lo)));
}
function blocks(groups3, rowOf) {
  const out = [];
  for (const g of groups3) {
    const rows4 = g.flatMap((leaf) => rowOf.has(leaf) ? [rowOf.get(leaf)] : []);
    if (rows4.length >= 2) out.push({ from: Math.min(...rows4), to: Math.max(...rows4) });
  }
  return out;
}
function nearest(cosines, k) {
  const all = cosines.flatMap((c, at) => c === void 0 ? [] : [{ at, cosine: c }]);
  return all.sort((a, b) => b.cosine - a.cosine || a.at - b.at).slice(0, Math.max(0, k));
}
function labelled(n2) {
  const every2 = n2 <= 24 ? 1 : n2 <= 60 ? 5 : n2 <= 140 ? 10 : n2 <= 300 ? 25 : 50;
  const out = [];
  for (let i = 0; i < n2; i++) if (i === 0 || (i + 1) % every2 === 0) out.push(i);
  return out;
}
function channel(hex2, at) {
  const v = parseInt(hex2.slice(at, at + 2), 16) / 255;
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}
function toLab(hex2) {
  const h = hex2.trim();
  if (h.length !== 7 || h[0] !== "#" || Number.isNaN(parseInt(h.slice(1), 16))) return null;
  const [r, g, b] = [channel(h, 1), channel(h, 3), channel(h, 5)];
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s2 = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s2, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s2, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s2];
}
function byte(linear) {
  const v = linear <= 31308e-7 ? 12.92 * linear : 1.055 * Math.pow(linear, 1 / 2.4) - 0.055;
  return Math.round(255 * Math.min(1, Math.max(0, v)));
}
function mix(from2, to2, t) {
  const [a, b] = [toLab(from2), toLab(to2)];
  if (!a || !b) return "rgb(128 128 128)";
  const [L, A, B] = [0, 1, 2].map((i) => a[i] + (b[i] - a[i]) * Math.min(1, Math.max(0, t)));
  const l = Math.pow(L + 0.3963377774 * A + 0.2158037573 * B, 3);
  const m = Math.pow(L - 0.1055613458 * A - 0.0638541728 * B, 3);
  const s2 = Math.pow(L - 0.0894841775 * A - 1.291485548 * B, 3);
  return `rgb(${byte(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s2)} ${byte(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s2)} ${byte(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s2)})`;
}

// demo/web/src/tabs/chunktext.ts
init_dom();
function chunkText(text, chunks, link2, marks2, near = /* @__PURE__ */ new Map()) {
  const box6 = el("div", { class: "doc chunked", tabindex: "0", "aria-label": "The document, by chunk" });
  let drawn2;
  link2.on((f) => {
    if (f.term !== drawn2) {
      drawn2 = f.term;
      const seen2 = /* @__PURE__ */ new Set();
      box6.replaceChildren(
        ...pieces(text, chunks, f.term === null ? [] : marks2(f.term)).map((p) => {
          const body2 = p.marked ? el("mark", { class: "occ", text: p.text }) : p.text;
          if (p.chunk === null) return el("span", {}, body2);
          const first = !seen2.has(p.chunk);
          seen2.add(p.chunk);
          const span2 = el("span", { class: near.has(p.chunk) ? "ck near" : "ck", title: near.get(p.chunk), "data-chunk": String(p.chunk), style: `--ck: ${ordered(p.chunk, chunks.length)}` }, first ? el("sup", { text: String(p.chunk + 1) }) : null, body2);
          span2.addEventListener("mouseenter", () => link2.chunk(p.chunk));
          return span2;
        })
      );
    }
    for (const span2 of box6.querySelectorAll(".ck")) span2.classList.toggle("lit", span2.dataset.chunk === String(f.chunk));
  });
  box6.addEventListener("mouseleave", () => link2.chunk(null));
  return box6;
}
function follow(box6, link2) {
  link2.on((f) => {
    if (f.chunk === null || box6.matches(":hover")) return;
    const span2 = box6.querySelector(`.ck[data-chunk="${f.chunk}"]`);
    if (span2) box6.scrollTop = Math.max(0, span2.offsetTop - box6.offsetTop - 12);
  });
}

// demo/web/src/learn/figures/matrix.ts
init_dom();
var SIDE = 520;
function similarityMatrix(m, link2) {
  const n2 = m.rows.length;
  const [lo, hi] = extent(m.upper);
  const cell = Math.max(1, Math.min(44, Math.floor(SIDE / n2)));
  const side = n2 * cell;
  const canvas = el("canvas", { role: "img", "aria-label": `Similarity matrix of ${n2} chunks: cosines from ${lo.toFixed(3)} to ${hi.toFixed(3)}` });
  const draw2 = () => {
    const ratio = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
    const px = Math.max(1, Math.round(cell * ratio));
    canvas.width = n2 * px;
    canvas.height = n2 * px;
    const g = canvas.getContext("2d");
    if (!g) return;
    const css = getComputedStyle(document.documentElement);
    const [from2, to2] = [css.getPropertyValue("--seq-from"), css.getPropertyValue("--seq-to")];
    const steps2 = Array.from({ length: 64 }, (_, i) => mix(from2, to2, i / 63));
    for (let a = 0; a < n2; a++) {
      for (let b = 0; b < n2; b++) {
        g.fillStyle = steps2[a === b ? 63 : Math.round(63 * share(cosineAt(m.upper, n2, a, b), lo, hi))];
        g.fillRect(b * px, a * px, px, px);
      }
    }
  };
  draw2();
  const scheme = matchMedia("(prefers-color-scheme: dark)");
  const recolour = () => {
    if (canvas.isConnected) draw2();
    else scheme.removeEventListener("change", recolour);
  };
  scheme.addEventListener("change", recolour);
  const over = s("svg", { viewBox: `0 0 ${n2} ${n2}`, preserveAspectRatio: "none", class: "viz over", "aria-hidden": "true" });
  const rowOf = new Map(m.rows.map((leaf, row) => [leaf, row]));
  for (const b of blocks(m.groups, rowOf)) over.append(s("rect", { x: b.from, y: b.from, width: b.to - b.from + 1, height: b.to - b.from + 1, class: "block" }));
  const across = s("rect", { x: 0, width: n2, height: 1, class: "cross-band" });
  const down2 = s("rect", { y: 0, width: 1, height: n2, class: "cross-band" });
  const pick = s("rect", { width: 1, height: 1, class: "cross-cell" });
  const cross = s("g", { class: "cross-on", visibility: "hidden" }, across, down2, pick);
  over.append(cross);
  const name = (row) => `chunk ${m.rows[row] + 1}`;
  const said3 = (row) => {
    const c = m.chunks[m.rows[row]];
    return short(m.text.slice(c.start, c.end), 90);
  };
  const rest2 = `Point at a cell to read its two chunks. Cosines here run from ${lo.toFixed(3)} to ${hi.toFixed(3)}.`;
  const info = el("p", { class: "info", role: "status", text: rest2 });
  let at = null;
  const show4 = (row, col) => {
    at = [row, col];
    across.setAttribute("y", String(row));
    down2.setAttribute("x", String(col));
    pick.setAttribute("x", String(col));
    pick.setAttribute("y", String(row));
    cross.setAttribute("visibility", "visible");
    info.textContent = row === col ? `${name(row)} with itself: ${said3(row)}` : `${name(row)} and ${name(col)}: cosine ${cosineAt(m.upper, n2, row, col).toFixed(3)}. ${name(row)}: ${said3(row)} / ${name(col)}: ${said3(col)}`;
    link2.chunk(m.rows[row]);
  };
  const leave = () => {
    at = null;
    cross.setAttribute("visibility", "hidden");
    info.textContent = rest2;
    link2.chunk(null);
  };
  const plot = el("div", { class: "plot", tabindex: "0", role: "application", "aria-label": "Similarity matrix: the arrow keys move from cell to cell", style: `width: ${side}px` }, canvas);
  plot.append(over);
  plot.addEventListener("mousemove", (e) => {
    const box6 = plot.getBoundingClientRect();
    const to2 = (v, size2) => Math.min(n2 - 1, Math.max(0, Math.floor(v / size2 * n2)));
    show4(to2(e.clientY - box6.top, box6.height), to2(e.clientX - box6.left, box6.width));
  });
  plot.addEventListener("mouseleave", leave);
  plot.addEventListener("blur", leave);
  plot.addEventListener("keydown", (e) => {
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    const d = step[e.key];
    if (!d) return;
    e.preventDefault();
    const [row, col] = at ?? [0, 0];
    show4(at ? Math.min(n2 - 1, Math.max(0, row + d[0])) : 0, at ? Math.min(n2 - 1, Math.max(0, col + d[1])) : Math.min(1, n2 - 1));
  });
  link2.on((f) => {
    if (at) return;
    const row = f.chunk === null ? void 0 : rowOf.get(f.chunk);
    cross.setAttribute("visibility", row === void 0 ? "hidden" : "visible");
    if (row === void 0) return;
    across.setAttribute("y", String(row));
    down2.setAttribute("x", String(row));
    pick.setAttribute("x", String(row));
    pick.setAttribute("y", String(row));
  });
  const marks2 = labelled(n2);
  const top = el("div", { class: "ticks top", "aria-hidden": "true", style: `width: ${side}px` }, ...marks2.map((i) => el("span", { style: `left: ${(i + 0.5) / n2 * 100}%`, text: String(m.rows[i] + 1) })));
  const left = el("div", { class: "ticks left", "aria-hidden": "true" }, ...marks2.map((i) => el("span", { style: `top: ${(i + 0.5) / n2 * 100}%`, text: String(m.rows[i] + 1) })));
  const outlined = over.querySelector(".block") !== null;
  const without2 = m.chunks.length - n2;
  const legend2 = el(
    "div",
    { class: "legend" },
    el("span", { class: "swatch ramp-key" }, `cosine ${lo.toFixed(3)} `, el("i", {}), ` ${hi.toFixed(3)}; a chunk with itself takes the far end`),
    outlined ? el("span", { class: "swatch block-key" }, el("i", {}), " chunks one coarser unit holds") : null,
    without2 > 0 ? el("span", { class: "muted", text: `${without2} ${without2 === 1 ? "chunk has" : "chunks have"} no vector and no row` }) : null
  );
  const rows4 = () => {
    const out = [["chunk", "other chunk", "cosine"]];
    for (let a = 0; a < n2; a++) for (let b = a + 1; b < n2; b++) out.push([String(m.rows[a] + 1), String(m.rows[b] + 1), String(cosineAt(m.upper, n2, a, b))]);
    return out;
  };
  return el("div", { class: "figure matrix" }, el("div", { class: "scroll" }, el("div", { class: "grid" }, el("div", {}), top, left, plot)), legend2, info, take("Similarity matrix", rows4));
}

// demo/web/src/learn/figures/meaningmap.ts
init_dom();
var W2 = 640;
var H = 340;
var PAD = { l: 34, r: 16, t: 16, b: 34 };
function meaningMap(m, link2) {
  const placed2 = m.chunks.map((c, i) => ({ c, i })).filter((p) => !p.c.empty);
  const xs = [...placed2.map((p) => p.c.x), ...m.spot ? [m.spot.x] : []];
  const ys = [...placed2.map((p) => p.c.y), ...m.spot ? [m.spot.y] : []];
  const zs = placed2.map((p) => p.c.z);
  const sx = scale(Math.min(...xs), Math.max(...xs), PAD.l + 24, W2 - PAD.r - 24);
  const sy = scale(Math.min(...ys), Math.max(...ys), H - PAD.b - 24, PAD.t + 24);
  const sz = scale(Math.min(...zs), Math.max(...zs), 5, 11);
  const at = new Map(placed2.map((p) => [p.i, [sx(p.c.x), sy(p.c.y)]]));
  const pct = (v) => v === void 0 ? "" : ` (${(v * 100).toFixed(0)}% of the variance)`;
  const near = m.spot ? m.chunks.map((_, i) => m.spot.cosine(i)) : [];
  const [lo, hi] = extent(near.flatMap((c) => c === void 0 ? [] : [c]));
  const svg = figure(W2, H, `Meaning map of ${placed2.length} chunks${m.spot ? `, with the query "${short(m.spot.text, 60)}" placed among them` : ""}`);
  svg.append(
    s("rect", { x: PAD.l, y: PAD.t, width: W2 - PAD.l - PAD.r, height: H - PAD.t - PAD.b, class: "frame" }),
    s("text", { x: (PAD.l + W2 - PAD.r) / 2, y: H - 10, class: "axis", "text-anchor": "middle" }, `first direction of meaning${pct(m.variance[0])}`),
    s("text", { x: 12, y: (PAD.t + H - PAD.b) / 2, class: "axis", "text-anchor": "middle", transform: `rotate(-90 12 ${(PAD.t + H - PAD.b) / 2})` }, `second direction${pct(m.variance[1])}`)
  );
  for (const r of regions(m.units, m.chunks)) {
    const pts = r.members.flatMap((i) => at.has(i) ? [at.get(i)] : []);
    const h = hull(pts);
    const g = s("g", { class: "region" });
    if (h.length >= 3) g.append(s("polygon", { points: h.map(([x, y]) => `${n(x)},${n(y)}`).join(" ") }));
    else if (h.length === 2) g.append(s("line", { x1: n(h[0][0]), y1: n(h[0][1]), x2: n(h[1][0]), y2: n(h[1][1]) }));
    g.append(s("title", {}, `Level ${r.unit.level} unit ${r.unit.item}: chunks ${r.members[0] + 1} to ${r.members[r.members.length - 1] + 1}`));
    svg.append(g);
  }
  if (placed2.length > 1) svg.append(s("polyline", { class: "trail", points: placed2.map((p) => at.get(p.i).map(n).join(",")).join(" ") }));
  if (m.spot) {
    const [qx, qy] = [sx(m.spot.x), sy(m.spot.y)];
    for (const hit of nearest(near, Math.min(3, Math.max(1, Math.floor(placed2.length / 2))))) {
      const to2 = at.get(hit.at);
      if (to2) svg.append(s("line", { x1: n(qx), y1: n(qy), x2: n(to2[0]), y2: n(to2[1]), class: "ray" }));
    }
  }
  const info = el("p", { class: "info", role: "status", text: "Point at a dot to read its chunk; the same chunk lights up in the text." });
  const dots = /* @__PURE__ */ new Map();
  const few = placed2.length <= 14;
  for (const p of placed2) {
    const [x, y] = at.get(p.i);
    const r = m.third ? sz(p.c.z) : 7;
    const names2 = m.terms(p.i);
    const left = x > W2 * 0.68;
    const label = `${p.i + 1}${few && names2.length ? ` \xB7 ${names2.slice(0, 2).join(", ")}` : ""}`;
    const cos = near[p.i];
    const warm = cos === void 0 ? 0 : share(cos, lo, hi);
    const g = s(
      "g",
      { class: "dot", tabindex: 0, role: "button", "aria-label": `Chunk ${p.i + 1} of ${m.chunks.length}${names2.length ? `: ${names2.join(", ")}` : ""}${cos === void 0 ? "" : `, cosine to the query ${cos.toFixed(3)}`}` },
      // A target larger than the mark.
      s("circle", { cx: n(x), cy: n(y), r: 18, class: "hit" }),
      // The glow: wider and stronger the closer the chunk is to the query.
      cos === void 0 ? null : s("circle", { cx: n(x), cy: n(y), r: n(r + 3 + 9 * warm), class: "glow", "fill-opacity": n(0.12 + 0.6 * warm) }),
      s("circle", { cx: n(x), cy: n(y), r: n(r), class: "mark", style: `fill: ${ordered(p.i, m.chunks.length)}` }),
      s("text", { x: n(x + (left ? -r - 5 : r + 5)), y: n(y + 4), class: "label", "text-anchor": left ? "end" : "start" }, label)
    );
    const point = () => link2.chunk(p.i);
    g.addEventListener("mouseenter", point);
    g.addEventListener("focus", point);
    g.addEventListener("mouseleave", () => link2.chunk(null));
    g.addEventListener("blur", () => link2.chunk(null));
    dots.set(p.i, g);
    svg.append(g);
  }
  if (m.spot) {
    const [qx, qy] = [sx(m.spot.x), sy(m.spot.y)];
    const left = qx > W2 * 0.68;
    svg.append(
      s(
        "g",
        { class: "query", role: "img", "aria-label": `The query: ${short(m.spot.text, 80)}` },
        s("path", { d: `M ${n(qx)} ${n(qy - 10)} L ${n(qx + 10)} ${n(qy)} L ${n(qx)} ${n(qy + 10)} L ${n(qx - 10)} ${n(qy)} Z`, class: "mark" }),
        s("text", { x: n(qx + (left ? -14 : 14)), y: n(qy + 4), class: "label", "text-anchor": left ? "end" : "start" }, "query"),
        s("title", {}, m.spot.text)
      )
    );
  }
  link2.on((f) => {
    for (const [i, g] of dots) g.classList.toggle("lit", i === f.chunk);
    svg.classList.toggle("dim", f.chunk !== null);
    if (f.chunk === null) return;
    const c = m.chunks[f.chunk];
    const cos = m.toNext(f.chunk);
    const names2 = m.terms(f.chunk);
    info.textContent = `Chunk ${f.chunk + 1} of ${m.chunks.length}, characters ${c.start} to ${c.end}${names2.length ? `, told apart by ${names2.join(", ")}` : ""}${cos === void 0 ? "" : `, cosine to the next ${cos.toFixed(3)}`}${near[f.chunk] === void 0 ? "" : `, cosine to the query ${near[f.chunk].toFixed(3)}`}: ${short(m.text.slice(c.start, c.end), 140)}`;
  });
  const others = m.units.length - m.chunks.length;
  const legend2 = el(
    "div",
    { class: "legend" },
    el("span", { class: "swatch ramp-key" }, "a chunk, coloured from the first ", el("i", {}), " to the last"),
    el("span", { class: "swatch trail-key" }, el("i", {}), " reading order"),
    m.third ? el("span", { class: "muted", text: "size: the third direction" }) : null,
    m.spot ? el("span", { class: "swatch query-key" }, el("i", {}), " the query") : null,
    m.spot ? el("span", { class: "swatch glow-key" }, el("i", {}), ` glow: cosine to the query, from ${lo.toFixed(3)} to ${hi.toFixed(3)}; lines join it to the closest`) : null,
    others > 0 ? el("span", { class: "muted", text: `${others} coarser ${others === 1 ? "unit is" : "units are"} not drawn as dots; one holding some of the chunks is a shaded region` }) : null
  );
  return el("div", { class: "figure" }, el("div", { class: "scroll" }, svg), legend2, info);
}

// demo/web/src/learn/figures/river.ts
init_dom();
var W3 = 640;
var H2 = 210;
var PAD2 = { l: 12, r: 12, t: 22, b: 10 };
function river(m, link2) {
  const x = scale(0, Math.max(1, m.length), PAD2.l, W3 - PAD2.r);
  const edges = streams(m.weights);
  const reach2 = Math.max(1e-9, ...edges.flatMap((e) => e.hi), ...edges.flatMap((e) => e.lo.map((v) => -v)));
  const y = scale(-reach2, reach2, H2 - PAD2.b, PAD2.t);
  const svg = figure(W3, H2, `Term river: ${m.terms.join(", ")}`);
  const stops2 = m.chunks.flatMap((c) => [x(c.start + (c.end - c.start) * 0.25), x(c.start + (c.end - c.start) * 0.75)]);
  const along = (v) => {
    const pts = v.flatMap((w, c) => [[stops2[2 * c], y(w)], [stops2[2 * c + 1], y(w)]]);
    return pts.length ? [[x(m.chunks[0].start), pts[0][1]], ...pts, [x(m.chunks[m.chunks.length - 1].end), pts[pts.length - 1][1]]] : pts;
  };
  const curve = (pts, first) => pts.map(([px, py], i) => {
    if (i === 0) return `${first}${n(px)} ${n(py)}`;
    const [qx, qy] = pts[i - 1];
    const mid = (qx + px) / 2;
    return `C${n(mid)} ${n(qy)} ${n(mid)} ${n(py)} ${n(px)} ${n(py)}`;
  }).join(" ");
  m.chunks.forEach((c, i) => {
    if (i) svg.append(s("line", { x1: n(x(c.start)), x2: n(x(c.start)), y1: PAD2.t - 4, y2: H2 - PAD2.b, class: "cut-line" }));
    svg.append(s("text", { x: n(x((c.start + c.end) / 2)), y: 12, class: "tick", "text-anchor": "middle" }, String(i + 1)));
  });
  const paths = m.terms.map((term, t) => {
    const up = along(edges[t].hi);
    const down2 = along(edges[t].lo).reverse();
    const p = s("path", { d: `${curve(up, "M")} ${curve(down2, "L")} Z`, class: "stream", style: `fill: var(--m${t})`, tabindex: 0, role: "button", "aria-label": `${term}, ${m.occurrences(term)} occurrences` }, s("title", {}, term));
    const on = () => link2.term(term);
    p.addEventListener("mouseenter", on);
    p.addEventListener("focus", on);
    svg.append(p);
    const widest = m.weights[t].indexOf(Math.max(...m.weights[t]));
    const thick = y(edges[t].lo[widest]) - y(edges[t].hi[widest]);
    if (thick >= 14 && m.chunks[widest]) {
      const c = m.chunks[widest];
      svg.append(s("text", { x: n(x((c.start + c.end) / 2)), y: n((y(edges[t].lo[widest]) + y(edges[t].hi[widest])) / 2 + 4), class: "stream-name", "text-anchor": "middle" }, term));
    }
    return p;
  });
  const IDLE2 = "Point at a stream or a name to mark that term in the text.";
  const info = el("p", { class: "info", role: "status", text: IDLE2 });
  const keys = m.terms.map((term, t) => {
    const b = el("button", { type: "button", class: "swatch key", style: `--mark: var(--m${t})` }, el("i", {}), ` ${term} `, el("span", { class: "muted", text: String(m.occurrences(term)) }));
    b.addEventListener("mouseenter", () => link2.term(term));
    b.addEventListener("focus", () => link2.term(term));
    b.addEventListener("click", () => link2.term(term));
    return b;
  });
  const clear = el("button", { type: "button", class: "small", text: "Clear" });
  clear.addEventListener("click", () => link2.term(null));
  link2.on((f) => {
    const at = f.term === null ? -1 : m.terms.indexOf(f.term);
    paths.forEach((p, t) => p.classList.toggle("faded", at >= 0 && t !== at));
    keys.forEach((k, t) => k.classList.toggle("on", t === at));
    clear.hidden = at < 0;
    if (at >= 0) {
      const where2 = m.weights[at].flatMap((w, c) => w > 0 ? [c + 1] : []);
      info.textContent = `"${m.terms[at]}" occurs ${m.occurrences(m.terms[at])} times; it is among the listed terms of ${where2.length === 1 ? "chunk" : "chunks"} ${where2.join(", ")}. Its occurrences are marked in the text.`;
    } else info.textContent = IDLE2;
  });
  return el("div", { class: "figure" }, el("div", { class: "scroll" }, svg), el("div", { class: "legend" }, keys, clear), info);
}

// demo/web/src/learn/figures/seismograph.ts
init_dom();
var W4 = 640;
var GUTTER = 150;
var RIGHT = 12;
var BAND = 14;
var CURVE = 120;
var ROW = 20;
function seismograph(m, link2) {
  const len = Math.max(1, m.text.length);
  const x = scale(0, len, GUTTER, W4 - RIGHT);
  const top = 8;
  const curveTop = top + BAND + 10;
  const base2 = curveTop + CURVE;
  const rowsTop = base2 + 26;
  const H3 = rowsTop + (m.strategies.length + 1) * ROW + 6;
  const hasCosine = m.gaps.some((g) => g.smoothed !== void 0);
  const svg = figure(W4, H3, `Topic seismograph: ${m.gaps.length} sentence gaps, ${m.gaps.filter((g) => g.cut).length} cuts`);
  svg.append(s("text", { x: GUTTER - 8, y: top + BAND - 3, class: "row-name", "text-anchor": "end" }, "chunks"));
  const bands = m.chunks.map((c, i) => {
    const r = s("rect", { x: n(x(c.start) + 1), y: top, width: n(Math.max(1, x(c.end) - x(c.start) - 2)), height: BAND, rx: 3, class: "band", style: `fill: ${ordered(i, m.chunks.length)}` }, s("title", {}, `Chunk ${i + 1}`));
    r.addEventListener("mouseenter", () => link2.chunk(i));
    r.addEventListener("mouseleave", () => link2.chunk(null));
    return r;
  });
  svg.append(...bands);
  link2.on((f) => bands.forEach((b, i) => b.classList.toggle("lit", i === f.chunk)));
  const values = m.gaps.map((g) => hasCosine ? g.smoothed : g.cost);
  const known = values.filter((v) => v !== void 0);
  const lo = hasCosine ? Math.min(...known) : 0;
  const hi = Math.max(...known, lo + 1e-9);
  const y = scale(lo, hi, base2, curveTop + 6);
  svg.append(
    s("line", { x1: GUTTER, x2: W4 - RIGHT, y1: base2, y2: base2, class: "axis-line" }),
    s("text", { x: GUTTER - 8, y: curveTop + 10, class: "tick", "text-anchor": "end" }, hasCosine ? hi.toFixed(2) : String(Math.round(hi))),
    s("text", { x: GUTTER - 8, y: base2, class: "tick", "text-anchor": "end" }, hasCosine ? lo.toFixed(2) : "0"),
    s("text", { x: GUTTER - 8, y: (curveTop + base2) / 2 + 4, class: "row-name", "text-anchor": "end" }, hasCosine ? "cosine across the gap" : "cost of a cut here")
  );
  if (hasCosine) {
    const pts = m.gaps.flatMap((g) => g.smoothed === void 0 ? [] : [[x(g.offset), y(g.smoothed)]]);
    if (pts.length > 1) {
      const line2 = pts.map(([px, py], i) => `${i ? "L" : "M"}${n(px)} ${n(py)}`).join(" ");
      svg.append(s("path", { d: `${line2} L${n(pts[pts.length - 1][0])} ${base2} L${n(pts[0][0])} ${base2} Z`, class: "area" }), s("path", { d: line2, class: "line" }));
    }
    const raw = m.gaps.flatMap((g) => g.raw === void 0 ? [] : [[x(g.offset), y(Math.max(lo, Math.min(hi, g.raw)))]]);
    if (raw.length > 1) svg.append(s("path", { d: raw.map(([px, py], i) => `${i ? "L" : "M"}${n(px)} ${n(py)}`).join(" "), class: "line raw" }));
  } else {
    for (const g of m.gaps) svg.append(s("line", { x1: n(x(g.offset)), x2: n(x(g.offset)), y1: base2, y2: n(y(g.cost)), class: g.cut ? "stem cut" : "stem" }));
  }
  for (const g of m.gaps) {
    if (!g.cut) continue;
    const gx = x(g.offset);
    const gy = y(hasCosine ? g.smoothed ?? lo : g.cost);
    svg.append(s("line", { x1: n(gx), x2: n(gx), y1: curveTop, y2: base2, class: "cut-line" }), s("path", { d: `M${n(gx)} ${n(gy - 6)} L${n(gx + 5)} ${n(gy)} L${n(gx)} ${n(gy + 6)} L${n(gx - 5)} ${n(gy)} Z`, class: "cut-mark" }));
  }
  const profile = m.gaps.filter((g) => g.cut).map((g) => g.offset);
  const rows4 = [
    { name: "this profile", note: `${m.chunks.length} chunks`, cuts: m.chunks.slice(1).map((c) => c.start) },
    ...m.strategies.map((t) => ({ name: t.name, note: `${t.chunks} chunks, ${t.shared} cuts shared, ${t.apart} not`, cuts: t.cuts.filter((c) => c > 0) }))
  ];
  rows4.forEach((r, i) => {
    const ry = rowsTop + i * ROW;
    const near = (c) => profile.some((p) => Math.abs(p - c) <= 2) || m.chunks.some((k) => k.start === c);
    svg.append(
      s("text", { x: GUTTER - 8, y: ry + 12, class: "row-name", "text-anchor": "end" }, short(r.name, 20), s("title", {}, `${r.name}: ${r.note}`)),
      s("rect", { x: GUTTER, y: ry + 2, width: W4 - RIGHT - GUTTER, height: ROW - 6, rx: 3, class: "barcode" }),
      ...r.cuts.map((c) => s("rect", { x: n(x(c) - 1), y: ry + 2, width: 2, height: ROW - 6, class: i === 0 || near(c) ? "tick-shared" : "tick-apart" }))
    );
  });
  const cross = s("line", { y1: curveTop, y2: base2, class: "cross", visibility: "hidden" });
  const pad = s("rect", { x: GUTTER, y: curveTop, width: W4 - RIGHT - GUTTER, height: CURVE, class: "pad", tabindex: 0, role: "slider", "aria-valuemin": 1, "aria-valuemax": m.gaps.length, "aria-label": "Sentence gaps; point or use the arrow keys" });
  svg.append(cross, pad);
  const info = el("p", { class: "info", role: "status", text: "Point at the curve to see the two sentences on either side of a gap." });
  const offsets2 = m.gaps.map((g) => g.offset);
  let picked2 = -1;
  const pick = (i) => {
    if (i < 0 || i >= m.gaps.length) return;
    picked2 = i;
    const g = m.gaps[i];
    cross.setAttribute("x1", n(x(g.offset)));
    cross.setAttribute("x2", n(x(g.offset)));
    cross.setAttribute("visibility", "visible");
    const [before, after2] = aroundGap(m.text, offsets2, i);
    const value = g.smoothed !== void 0 ? `cosine ${g.smoothed.toFixed(3)}${g.depth > 0 ? `, depth ${g.depth.toFixed(3)}` : ""}` : `cost ${g.cost}`;
    info.replaceChildren(
      el("b", { text: `Gap ${i + 1} of ${m.gaps.length}${g.cut ? " (cut)" : ""}` }),
      `, ${cutReason(g.reason)}, ${value}. `,
      el("span", { class: "quote", text: short(before, 110) }),
      el("span", { class: "muted", text: g.cut ? "  \u2702  " : "  \xB7  " }),
      el("span", { class: "quote", text: short(after2, 110) || "(the end)" })
    );
    pad.setAttribute("aria-valuenow", String(i + 1));
    pad.setAttribute("aria-valuetext", `Gap ${i + 1} of ${m.gaps.length}`);
    const at = m.chunks.findIndex((c) => g.offset > c.start && g.offset <= c.end);
    link2.chunk(at < 0 ? null : at);
  };
  pad.addEventListener("mousemove", (ev) => {
    const box6 = svg.getBoundingClientRect();
    const at = (ev.clientX - box6.left) / box6.width * W4;
    let best2 = 0;
    m.gaps.forEach((g, i) => {
      if (Math.abs(x(g.offset) - at) < Math.abs(x(m.gaps[best2].offset) - at)) best2 = i;
    });
    pick(best2);
  });
  pad.addEventListener("keydown", (ev) => {
    const step = ev.key === "ArrowRight" ? 1 : ev.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    ev.preventDefault();
    pick(Math.max(0, Math.min(m.gaps.length - 1, picked2 + step)));
  });
  pad.addEventListener("mouseleave", () => link2.chunk(null));
  const cuts = m.gaps.filter((g) => g.cut).length;
  const legend2 = el(
    "div",
    { class: "legend" },
    el("span", { class: "swatch cut-key" }, el("i", {}), ` a gap the chunker cut at (${cuts})`),
    m.strategies.length ? el("span", { class: "swatch shared-key" }, el("i", {}), " a cut this profile also makes") : null,
    m.strategies.length ? el("span", { class: "swatch apart-key" }, el("i", {}), " a cut only that budget makes") : null
  );
  const how = hasCosine ? `The line is the cosine between the sentences on each side of a gap, smoothed over ${m.smoothing} (window ${m.window}); the thin line is the raw value. A valley is a change of topic.` : "This graph holds no sentence vectors, so there is no cosine to draw: each stem is what the chunker charges to cut at that gap, and a short stem is an easy cut (a paragraph or a heading).";
  return el("div", { class: "figure" }, el("p", { class: "muted", text: how }), el("div", { class: "scroll" }, svg), legend2, info);
}

// demo/web/src/tabs/projection.ts
var box4 = () => $("projection-out");
var MATRIX_ROWS = 512;
var CLOSEST = 5;
var seen = null;
var pairs = null;
var unpaired = null;
var spot = null;
var freshAsk = latest();
var typed;
function budgets(s2) {
  const out = [];
  for (const item of s2.split(",")) {
    const [name, max, target] = item.split(":").map((x) => x.trim());
    const m = parseInt(max ?? "", 10);
    const t = parseInt(target ?? "", 10);
    if (name && m > 0) out.push({ name, maxTokens: m, targetTokens: t > 0 ? Math.min(t, m) : m });
  }
  return out;
}
var micro = (v) => v === void 0 ? void 0 : Number(v) / 1e6;
function show2(r, text) {
  const units = (r.projection?.points ?? []).map((q2) => ({ item: q2.item, start: q2.start, end: q2.end, level: q2.level, x: q2.x, y: q2.y, z: q2.z, empty: q2.empty }));
  const chunks = leaves(units);
  const link2 = linker();
  const stacks = new Map(r.chunkTermStacks.map((k) => [k.unit, k]));
  const docTerms = r.documentTermStack?.segments ?? [];
  const docTotal = r.documentTermStack?.totalWeight ?? 0;
  const listed5 = spread(chunks.map((c) => stacks.get(c.item)?.segments ?? []));
  const named6 = chunks.map((c) => {
    const k = stacks.get(c.item);
    return k ? distinctive(k.segments, k.totalWeight, docTerms, docTotal, 3, listed5, chunks.length) : [];
  });
  const cosines = new Map((r.projection?.points ?? []).map((q2) => [q2.item, q2.adjacentCosine]));
  const parts = [];
  if (chunks.some((c) => !c.empty)) {
    const model3 = r.projection?.model;
    const toQuery = spot ? chunks.map((c) => c.empty ? void 0 : spot.byItem.get(c.item)) : [];
    const close = nearest(toQuery, Math.min(CLOSEST, Math.max(1, Math.floor(toQuery.filter((c) => c !== void 0).length / 2))));
    const reader = chunkText(
      text,
      chunks,
      link2,
      (term) => {
        const t = docTerms.find((d) => d.term === term);
        return (t?.occStart ?? []).map((a, i) => [a, t?.occEnd?.[i] ?? a]);
      },
      new Map(close.map((h, rank2) => [h.at, `Closest to the query: number ${rank2 + 1}, cosine ${h.cosine.toFixed(3)}`]))
    );
    follow(reader, link2);
    parts.push(
      el("h3", { text: "Meaning map" }),
      el("p", { class: "muted", text: `Each dot is one chunk's vector from ${model3 ? `${model3.id}@${model3.revision}` : "the graph"}, placed by its two main directions of meaning. The line follows reading order: a document that wanders draws a long trail, and one that stays on a topic stays in one place.` }),
      el("div", { class: "map-and-text" }, meaningMap({ units, chunks, variance: r.projection?.explainedVariance ?? [], terms: (i) => named6[i], toNext: (i) => cosines.get(chunks[i].item), text, third: r.projection?.pcaDims === 3, spot: spot ? { text: spot.text, x: spot.x, y: spot.y, cosine: (i) => toQuery[i] } : void 0 }, link2), el("div", {}, el("h4", { text: "The text, by chunk" }), reader))
    );
    if (spot && close.length) {
      const list6 = el("ol", { class: "closest", id: "projection-closest" });
      for (const h of close) {
        const c = chunks[h.at];
        const row = el("li", { tabindex: "0", "data-chunk": String(h.at) }, el("b", { text: `chunk ${h.at + 1}` }), ` ${h.cosine.toFixed(3)} `, el("span", { class: "muted", text: short(text.slice(c.start, c.end), 110) }));
        row.addEventListener("mouseenter", () => link2.chunk(h.at));
        row.addEventListener("focus", () => link2.chunk(h.at));
        row.addEventListener("mouseleave", () => link2.chunk(null));
        row.addEventListener("blur", () => link2.chunk(null));
        list6.append(row);
      }
      parts.push(el("h4", { text: `Closest to "${short(spot.text, 60)}" by cosine` }), list6, el("p", { class: "muted", text: "The glow and this list are the true cosines between the query's vector and each chunk's. Where the query sits is its shadow in the map's two directions, so the closest chunk is not always the nearest dot." }));
    }
    const place4 = new Map(chunks.map((c, i) => [c.item, i]));
    const rows5 = pairs ? pairs.items.flatMap((item) => place4.has(item) ? [place4.get(item)] : []) : [];
    if (pairs && rows5.length === pairs.items.length && rows5.length > 1) {
      parts.push(
        el("h3", { text: "Similarity matrix" }),
        el("p", { class: "muted", text: "Every chunk against every other: a cell is the cosine between two chunks' vectors, shaded within this document's own range, so the picture has contrast even when every pair is close. A square in the diagonal's own colour around it is a run of chunks that say similar things; a cell of that colour far from the diagonal is the text coming back to something it said before." }),
        similarityMatrix({ chunks, rows: rows5, upper: pairs.upper, groups: regions(units, chunks).map((g) => g.members), text }, link2)
      );
    } else if (unpaired !== null) {
      parts.push(el("h3", { text: "Similarity matrix" }), el("p", { class: "muted", id: "matrix-none", text: `Not drawn: ${unpaired}` }));
    }
  } else {
    parts.push(el("h3", { text: "Meaning map" }), el("p", { class: "muted", text: "No vectors in this graph: analyze with a profile that embeds, such as default-v1, and an embedding model." }));
  }
  if (r.driftCurve?.gaps.length) {
    const d = r.driftCurve;
    parts.push(
      el("h3", { text: "Topic seismograph" }),
      seismograph(
        {
          gaps: d.gaps.map((g) => ({ offset: g.gapOffset, raw: micro(g.rawCosineMicro), smoothed: micro(g.smoothedCosineMicro), depth: Number(g.depthScoreMicro) / 1e6, cost: g.cost, reason: g.reason, cut: g.isChunkCut })),
          chunks,
          strategies: (r.strategyMatrix?.strategies ?? []).map((t) => ({ name: t.name, chunks: t.chunkCount, shared: t.matchedCutsWithBaseline, apart: t.disagreementsWithBaseline, cuts: t.cutStarts })),
          text,
          window: d.window,
          smoothing: d.smoothing
        },
        link2
      )
    );
  }
  const withStack = chunks.filter((c) => stacks.has(c.item));
  if (docTerms.length && withStack.length > 1) {
    const uneven = input("projection-uneven").checked;
    const terms = riverTerms(docTerms, docTotal, withStack.map((c) => ({ terms: stacks.get(c.item).segments, total: stacks.get(c.item).totalWeight })), 8, uneven);
    const weights = terms.map((t) => withStack.map((c) => stacks.get(c.item).segments.find((x) => x.term === t)?.weight ?? 0));
    if (terms.length) {
      parts.push(
        el("h3", { text: "Term river" }),
        el("p", { class: "muted", text: uneven ? "The terms whose weight is least evenly spread over the chunks, so words every chunk uses alike are left out. A stream is as thick over a chunk as the term's weight there." : "The document's heaviest terms. A stream is as thick over a chunk as the term's weight there." }),
        river({ terms, weights, chunks: withStack, occurrences: (t) => docTerms.find((d) => d.term === t)?.occStart?.length ?? 0, length: text.length }, link2)
      );
    }
  }
  const m = r.strategyMatrix;
  const rows4 = chunks.map((c, i) => [String(i + 1), `${c.start}..${c.end}`, named6[i].join(", "), (stacks.get(c.item)?.segments ?? []).slice(0, 6).map((t) => `${t.term} ${t.weight.toFixed(1)}`).join(", "), short(text.slice(c.start, c.end), 60)]);
  parts.push(
    el(
      "details",
      { class: "tables" },
      el("summary", { text: "As tables" }),
      chunks.length ? table(["chunk", "characters", "told apart by", "heaviest terms", "text"], rows4) : "",
      chunks.length ? take("Chunks", () => [["chunk", "start", "end", "told apart by", "x", "y", "text"], ...chunks.map((c, i) => [String(i + 1), String(c.start), String(c.end), named6[i].join(" "), String(c.x), String(c.y), text.slice(c.start, c.end)])]) : "",
      m?.strategies.length ? el("h4", { text: "Chunking budgets" }) : "",
      m?.strategies.length ? table(
        ["strategy", "max", "target", "chunks", "over budget", "cost", "cuts shared", "disagreements"],
        m.strategies.map((t) => [t.name, String(t.budget?.maxTokens ?? ""), String(t.budget?.targetTokens ?? ""), String(t.chunkCount), String(t.overBudgetCount), String(t.totalCost), String(t.matchedCutsWithBaseline), String(t.disagreementsWithBaseline)])
      ) : ""
    )
  );
  box4().replaceChildren(...parts);
}
var dims = () => $("projection-dims").value === "3" ? 3 : 2;
function placed(r, text) {
  const q2 = r.query;
  if (!q2) return null;
  return { text, x: q2.x, y: q2.y, byItem: new Map((r.projection?.points ?? []).map((p, i) => [p.item, q2.cosines[i]])), model: q2.modelName };
}
async function ask() {
  const now = seen;
  const out = $("projection-query-out");
  const text = input("projection-query").value.trim();
  const mine = freshAsk();
  if (!now || !text) {
    out.replaceChildren();
    if (spot && now) {
      spot = null;
      show2(now.r, now.text);
    }
    spot = null;
    return;
  }
  if (!(now.r.projection?.points ?? []).some((q2) => !q2.empty)) return void say(out, "This graph has no vectors to place a query among.");
  say(out, "Placing the query\u2026", "busy");
  try {
    const r = await analysis.projectChunks({ graph: now.graph, offsets: 1 /* UTF16 */, pcaDims: dims(), maxStackSegments: 1, query: text });
    if (!mine() || seen !== now) return;
    spot = placed(r, text);
    if (!spot) return void say(out, "The server answered without a query point: it is older than this page.", "error");
    show2(now.r, now.text);
    say(out, `Embedded by ${spot.model} as a query and placed among the chunks.`);
  } catch (e) {
    if (!mine() || seen !== now) return;
    out.replaceChildren(failed(explain(e)));
  }
}
async function answer(base2, vectors, text) {
  let pairwise = vectors ? { level: 0, maxItems: MATRIX_ROWS } : void 0;
  let query = vectors && text ? text : void 0;
  let noQuery;
  let noMatrix;
  for (; ; ) {
    try {
      return { r: await analysis.projectChunks({ ...base2, pairwise, query }), noQuery, noMatrix };
    } catch (e) {
      if (query !== void 0 && declinedOver(e, "query")) {
        query = void 0;
        noQuery = e;
      } else if (pairwise && declinedOver(e, "pairwise")) {
        pairwise = void 0;
        noMatrix = e;
      } else throw e;
    }
  }
}
var freshRender4 = latest();
async function render5() {
  const mine = freshRender4();
  const d = doc();
  if (!d) return void box4().replaceChildren(el("p", { class: "muted", text: "Analyze a document first." }));
  clearTimeout(typed);
  const text = input("projection-query").value.trim();
  const out = $("projection-query-out");
  try {
    const got = await answer(
      {
        graph: d.graph,
        offsets: 1 /* UTF16 */,
        pcaDims: dims(),
        // Enough of each stack to tell a chunk's own terms from the document's.
        maxStackSegments: 32,
        includeDriftCurve: true,
        includeStrategyMatrix: true,
        strategyBudgets: budgets(input("projection-budgets").value)
      },
      d.vectors,
      text
    );
    if (!mine()) return;
    const r = got.r;
    seen = { r, text: d.source, graph: d.graph };
    pairs = r.pairwise ? { items: r.pairwise.items, upper: r.pairwise.cosines } : null;
    unpaired = got.noMatrix === void 0 ? null : explain(got.noMatrix).text;
    clearTimeout(typed);
    const edited = input("projection-query").value.trim() !== text;
    spot = text && !edited ? placed(r, text) : null;
    show2(r, d.source);
    if (edited) await ask();
    else if (spot) say(out, `Embedded by ${spot.model} as a query and placed among the chunks.`);
    else if (got.noQuery !== void 0) out.replaceChildren(failed(explain(got.noQuery)));
    else if (text) await ask();
    else out.replaceChildren();
  } catch (e) {
    if (!mine()) return;
    seen = null;
    box4().replaceChildren(failed(explain(e)));
  }
}
function init12() {
  const again = lazy($("analyze-projection"), () => void render5());
  onDoc(() => again());
  const go2 = $("projection-run");
  go2.addEventListener("click", () => void busy(go2, render5));
  $("projection-uneven").addEventListener("change", () => seen ? show2(seen.r, seen.text) : void render5());
  const query = input("projection-query");
  const place4 = $("projection-ask");
  const now = () => {
    clearTimeout(typed);
    void busy(place4, ask);
  };
  place4.addEventListener("click", now);
  query.addEventListener("keydown", (e) => {
    if (e.key === "Enter") now();
  });
  query.addEventListener("input", () => {
    clearTimeout(typed);
    typed = setTimeout(() => void ask(), 500);
  });
}

// demo/web/src/tabs/search.ts
init_turbo_search_pb();
init_act();
init_dom();

// demo/web/src/frames.ts
init_esm();
init_turbo_vocabulary_pb();
init_turbo_search_pb();
var MAX_FRAME_BYTES = (64 << 20) - 16;
var MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024;
function bytes(b) {
  return b;
}
function prefix(n2) {
  if (n2 > MAX_FRAME_BYTES) throw new RangeError(`a frame of ${n2} bytes is over the ${MAX_FRAME_BYTES} byte limit`);
  const p = new Uint8Array(5);
  new DataView(p.buffer).setUint32(1, n2, false);
  return p;
}
function envelope(message) {
  const out = new Uint8Array(5 + message.length);
  out.set(prefix(message.length));
  out.set(message, 5);
  return out;
}
function varint(n2) {
  const out = [];
  let v = n2;
  while (v >= 128) {
    out.push(v % 128 | 128);
    v = Math.floor(v / 128);
  }
  out.push(v);
  return Uint8Array.from(out);
}
function fieldHead(field3, n2) {
  const tag = varint(field3 * 8 + 2);
  const len = varint(n2);
  const out = new Uint8Array(tag.length + len.length);
  out.set(tag);
  out.set(len, tag.length);
  return out;
}
function textFrame(head2, field3, text) {
  const fh = fieldHead(field3, text.size);
  return [prefix(head2.length + fh.length + text.size), head2, fh, text];
}
function body(parts) {
  const b = new Blob(parts, { type: "application/octet-stream" });
  if (b.size > MAX_UPLOAD_BYTES) throw new RangeError(`the upload is ${b.size} bytes, over the 2 GiB cap`);
  return b;
}
function importBody(header, file) {
  return body([envelope(toBinary(ImportDictionaryHeaderSchema, create(ImportDictionaryHeaderSchema, header))), file]);
}
function learnBody(header, docs) {
  const parts = [envelope(toBinary(LearnVocabularyHeaderSchema, create(LearnVocabularyHeaderSchema, header)))];
  for (const d of docs) {
    if (typeof d === "string") {
      parts.push(envelope(toBinary(LearnVocabularyDocumentSchema, create(LearnVocabularyDocumentSchema, { text: d }))));
    } else {
      parts.push(...textFrame(new Uint8Array(0), 1, d));
    }
  }
  return body(parts);
}
function indexBody(index, docs) {
  const parts = [];
  for (const d of docs) {
    if (typeof d.text === "string") {
      const m = create(IndexDocumentRequestSchema, { indexName: index, docId: d.id, text: d.text });
      parts.push(envelope(toBinary(IndexDocumentRequestSchema, m)));
    } else {
      const head2 = bytes(toBinary(IndexDocumentRequestSchema, create(IndexDocumentRequestSchema, { indexName: index, docId: d.id })));
      parts.push(...textFrame(head2, 3, d.text));
    }
  }
  return body(parts);
}

// demo/web/src/highlight.ts
function boundary(bytes4, at) {
  let i = Math.max(0, Math.min(bytes4.length, at));
  while (i > 0 && i < bytes4.length && (bytes4[i] & 192) === 128) i--;
  return i;
}
function pieces2(text, chunkStart, matches2) {
  const bytes4 = new TextEncoder().encode(text);
  const inside = matches2.map((m) => ({ ...m, start: boundary(bytes4, m.start - chunkStart), end: boundary(bytes4, m.end - chunkStart) })).filter((m, i) => matches2[i].start >= chunkStart && matches2[i].end - chunkStart <= bytes4.length && m.end > m.start && !(m.start === 0 && m.end === bytes4.length));
  const cuts = [.../* @__PURE__ */ new Set([0, bytes4.length, ...inside.flatMap((m) => [m.start, m.end])])].sort((a, b) => a - b);
  const dec6 = new TextDecoder();
  const out = [];
  for (let i = 0; i + 1 < cuts.length; i++) {
    const [a, b] = [cuts[i], cuts[i + 1]];
    const on = inside.filter((m) => m.start <= a && m.end >= b);
    const piece = { text: dec6.decode(bytes4.subarray(a, b)), sources: [...new Set(on.map((m) => m.source))], labels: [...new Set(on.map((m) => m.label).filter(Boolean))] };
    const last4 = out[out.length - 1];
    if (last4 && !last4.sources.length && !piece.sources.length) last4.text += piece.text;
    else out.push(piece);
  }
  return out;
}
function unplaced(text, chunkStart, matches2) {
  const length = new TextEncoder().encode(text).length;
  return matches2.filter((m) => m.start < chunkStart || m.end - chunkStart > length || m.end <= m.start || m.start === chunkStart && m.end - chunkStart === length);
}

// demo/web/src/tabs/search.ts
init_permit();
init_rpc();

// demo/web/src/upload.ts
init_esm();
init_esm2();
init_rpc();
function put2(method, bodyBlob, signal, sent2) {
  return new Promise((resolve, reject) => {
    const stopped = () => reject(new ConnectError("the upload was stopped", Code.Canceled));
    if (signal?.aborted) return stopped();
    const x = new XMLHttpRequest();
    x.open("PUT", `${base()}/upload/${method.parent.typeName}/${method.name}`);
    x.responseType = "arraybuffer";
    x.setRequestHeader("content-type", "application/octet-stream");
    const t = token();
    if (t) x.setRequestHeader("authorization", `Bearer ${t}`);
    const total = bodyBlob.size;
    x.upload.addEventListener("progress", (e) => sent2?.(e.loaded, total));
    x.upload.addEventListener("load", () => sent2?.(total, total));
    const abort = () => x.abort();
    signal?.addEventListener("abort", abort, { once: true });
    x.addEventListener("loadend", () => signal?.removeEventListener("abort", abort));
    x.addEventListener("abort", stopped);
    x.addEventListener("error", () => reject(new ConnectError("the demo did not answer the upload", Code.Unavailable)));
    x.addEventListener("load", () => {
      if (x.status !== 200) return reject(refusal(x.status, (name) => x.getResponseHeader(name)));
      try {
        resolve(fromBinary(method.output, new Uint8Array(x.response)));
      } catch (e) {
        reject(e);
      }
    });
    sent2?.(0, total);
    x.send(bodyBlob);
  });
}
function refusal(http, header) {
  const status3 = Number(header("grpc-status") ?? "");
  const code = status3 > 0 && status3 <= 16 ? status3 : Code.Unknown;
  let message = header("grpc-message") ?? `HTTP ${http}`;
  try {
    message = decodeURIComponent(message);
  } catch {
  }
  if (http === 415) message = "the demo wants application/octet-stream";
  if (http === 413) message = `${message} (HTTP 413: over the 2 GiB cap)`;
  const meta = new Headers();
  for (const k of ["turbo-code", "turbo-field"]) {
    const v = header(k);
    if (v !== null) meta.set(k, v);
  }
  return new ConnectError(message, code, meta);
}

// demo/web/src/tabs/search.ts
var caps = null;
var indexing = null;
var select2 = (id) => $(id);
var freshList2 = latest();
async function list3() {
  const mine = freshList2();
  const box6 = $("search-indexes");
  try {
    const r = await search.listIndexes({});
    if (!mine()) return;
    options(select2("search-index"), r.indexes.map((i) => i.indexName), void 0, "no index yet");
    box6.replaceChildren(
      r.indexes.length ? table(
        ["index", "model", "dim", "metric", "storage", "documents", "chunks", ""],
        r.indexes.map((i) => [
          i.indexName,
          i.space?.model ? `${i.space.model.id}@${i.space.model.revision}` : "",
          String(i.space?.dim ?? ""),
          DistanceMetric[i.metric] ?? "",
          VectorStorageKind[i.storage] ?? "",
          String(i.documentCount),
          String(i.chunkCount),
          deleteButton2(i.indexName)
        ])
      ) : el("p", { class: "muted", text: "No index yet: create one from an embedding bundle." })
    );
  } catch (e) {
    if (!mine()) return;
    const down2 = reachable() === false;
    options(select2("search-index"), [], void 0, down2 ? "the server is not reachable" : "the indexes could not be listed");
    box6.replaceChildren(el("p", { class: "error", text: down2 ? "The server is not reachable, so its indexes cannot be listed." : describe(e) }));
  }
}
function deleteButton2(name) {
  return confirmed("Delete", `Delete ${name}?`, async () => {
    await search.deleteIndex({ indexName: name });
    await list3();
  }, off(TurboSearchService.method.deleteIndex));
}
async function createIndex(ev) {
  ev.preventDefault();
  const note5 = $("search-create-note");
  const name = input("search-create-name").value.trim();
  const bundle = caps?.bundles.find((b) => b.name === select2("search-create-bundle").value);
  const model3 = bundle?.model;
  if (!name || !bundle || !model3) {
    say(note5, "Name the index and pick an embedding bundle.", "error");
    return;
  }
  await busy(submitter(ev), async () => {
    try {
      await search.createIndex({
        spec: {
          indexName: name,
          space: { model: { id: model3.id, revision: model3.revision, sha256: model3.sha256 }, dim: bundle.widths[0] ?? 0, normalization: 1 /* UNIT */ },
          metric: 0 /* COSINE */,
          storage: 0 /* FLAT_F32 */,
          embedBundle: bundle.name,
          collectionName: input("search-create-collection").value.trim(),
          chunkBudgetTokens: 0
        }
      });
      say(note5, `Created ${name}.`);
      await list3();
      select2("search-index").value = name;
      select2("search-index").dispatchEvent(new Event("change", { bubbles: true }));
    } catch (e) {
      say(note5, explain(e));
    }
  });
}
async function addDocuments() {
  const note5 = $("search-add-note");
  const index = select2("search-index").value;
  const typed2 = document.getElementById("search-docs").value.split("\n\n").map((t) => t.trim()).filter((t) => t.length);
  const files = [...input("search-files").files ?? []];
  const docs = [
    ...typed2.map((t, i) => ({ id: `typed-${Date.now()}-${i + 1}`, text: t })),
    ...files.map((f) => ({ id: f.name, text: f }))
  ];
  if (!index || !docs.length) {
    say(note5, !index ? "Create or pick an index first." : "Type paragraphs (a blank line between) or pick files.", "error");
    return;
  }
  await busy($("search-add"), async () => {
    indexing?.abort();
    const ac = new AbortController();
    indexing = ac;
    try {
      const body2 = indexBody(index, docs);
      const r = await put2(TurboSearchService.method.indexDocuments, body2, ac.signal, sending(note5, count(docs.length, "document")));
      say(note5, `Indexed ${r.indexedDocuments} documents as ${r.indexedChunks} chunks.`);
      await list3();
    } catch (e) {
      say(note5, explain(e));
    } finally {
      if (indexing === ac) indexing = null;
    }
  }, $("search-add-stop"));
}
function heatView(r) {
  return el(
    "div",
    {},
    r.documentHeat.map(
      (d) => el(
        "div",
        { class: "lane" },
        el("span", { class: "lane-name", text: `${d.docId} (max ${d.maxScore.toFixed(3)})` }),
        el(
          "span",
          { class: "cells" },
          d.segments.map(
            (s2) => el("span", {
              class: "hcell",
              title: `${s2.chunkId} ${s2.span?.start ?? 0}..${s2.span?.end ?? 0}: ${s2.score.toFixed(3)}`,
              style: `opacity: ${(0.1 + 0.9 * (d.maxScore ? s2.score / d.maxScore : 0)).toFixed(2)}`
            })
          )
        )
      )
    )
  );
}
async function runSearch(ev) {
  ev.preventDefault();
  const out = $("search-results");
  const missing2 = !select2("search-index").value ? "Pick or create an index first." : !input("search-query").value.trim() ? "Enter something to search for." : "";
  if (missing2) return void out.replaceChildren(el("p", { class: "error", text: missing2 }));
  await busy(submitter(ev), async () => {
    try {
      const r = await search.search({
        indexName: select2("search-index").value,
        naturalQuery: input("search-query").value,
        topK: Math.max(1, parseInt(input("search-k").value, 10) || 10),
        rerankBundle: select2("search-rerank").value
      });
      const sources = [];
      const colour2 = (source) => {
        if (!sources.includes(source)) sources.push(source);
        return `var(--m${sources.indexOf(source) % 8})`;
      };
      const hits = r.hits.map((h, i) => {
        const a = h.attribution;
        const signals = a ? Object.entries(a.signalScores).map(([k, v]) => `${k} ${v.toFixed(3)}`).join(", ") : "";
        const matches2 = (a?.matchedSpans ?? []).map((m) => ({ source: m.source, label: m.label, start: m.span?.start ?? 0, end: m.span?.end ?? 0 }));
        const at = h.chunkSpan?.start ?? 0;
        const text = pieces2(h.text, at, matches2).map(
          (p) => p.sources.length ? el("mark", { style: `--mark: ${colour2(p.sources[0])}`, title: `${p.sources.join(", ")}${p.labels.length ? `: ${p.labels.join(", ")}` : ""}` }, p.text, el("sup", { text: p.sources.join("+") })) : p.text
        );
        const rest2 = unplaced(h.text, at, matches2).map((m) => `${m.source}${m.label ? `:${m.label}` : ""}`);
        return el(
          "div",
          { class: "hit" },
          el("div", { class: "head" }, el("b", { text: `${i + 1}. ${h.docId}` }), el("span", { class: "tag", text: h.score.toFixed(4) }), el("span", { class: "muted", text: ` ${h.chunkId}` })),
          el("p", { class: "doc flat" }, text),
          signals ? el("p", { class: "muted", text: `signals: ${signals}` }) : null,
          rest2.length ? el("p", { class: "muted", text: `matched the whole passage: ${[...new Set(rest2)].join("; ")}` }) : null
        );
      });
      const key4 = sources.length ? el("div", { class: "legend" }, el("span", { class: "muted", text: "matched by" }), sources.map((x) => el("span", { class: "swatch", style: `--mark: ${colour2(x)}` }, el("i", {}), ` ${x}`))) : null;
      out.replaceChildren(
        el("p", { class: "muted", text: `${r.hits.length} hits in ${r.resolvedIndex}; query terms: ${r.analyzedQueryTerms.join(" ") || "none"}` }),
        key4 ?? "",
        ...hits,
        r.hits.length ? take(`Search hits ${r.resolvedIndex}`, () => [
          ["rank", "document", "chunk", "score", "text", "signals"],
          ...r.hits.map((h, i) => [String(i + 1), h.docId, h.chunkId, h.score.toFixed(6), h.text, Object.entries(h.attribution?.signalScores ?? {}).map(([k, v]) => `${k} ${v.toFixed(6)}`).join("; ")])
        ]) : "",
        r.documentHeat.length ? el("h3", { text: "Document heat" }) : "",
        r.documentHeat.length ? heatKey("One cell per chunk, in reading order. Stronger colour is a higher score, relative to that document's best (max).") : "",
        heatView(r)
      );
      reveal(out);
    } catch (e) {
      out.replaceChildren(failed(explain(e)));
    }
  });
}
function stop4() {
  indexing?.abort();
  indexing = null;
}
function init13() {
  $("search-create").addEventListener("submit", createIndex);
  lock($("search-create"), TurboSearchService.method.createIndex);
  lock($("search-add-box"), TurboSearchService.method.indexDocuments);
  $("search-add").addEventListener("click", addDocuments);
  $("search-add-stop").addEventListener("click", stop4);
  $("search-form").addEventListener("submit", runSearch);
  const refreshButton = $("search-refresh");
  refreshButton.addEventListener("click", () => void busy(refreshButton, list3));
  const served2 = () => {
    const embed3 = caps?.bundles.filter((b) => b.task === "TASK_EMBED") ?? [];
    options(select2("search-create-bundle"), embed3.map((b) => b.name), embed3.map((b) => `${b.name} (dim ${b.widths[0] ?? "?"})`), whyNone("embedding model"));
    const rerank2 = caps?.bundles.filter((b) => b.task === "TASK_RERANK").map((b) => b.name) ?? [];
    if (caps) options(select2("search-rerank"), ["", ...rerank2], ["no rerank", ...rerank2]);
    else options(select2("search-rerank"), [], void 0, reachable() === false ? "the server is not reachable" : "no rerank");
  };
  onReachable(() => {
    if (!caps) served2();
  });
  onServed(() => void list3());
  onChange(() => void list3());
  onCapabilities((c) => {
    caps = c;
    served2();
  });
  onCapabilitiesFailed(served2);
}

// demo/web/src/tabs/semantic.ts
init_esm();
init_open_inference_grpc_pb();
init_act();
init_dom();
init_keep();
init_rpc();
var utf8 = new TextEncoder();
var select3 = (id) => $(id);
var caps2 = null;
function param2(p) {
  return create(InferParameterSchema, { parameterChoice: p });
}
function texts(name, values) {
  return { name, datatype: "BYTES", shape: [BigInt(values.length)], contents: { bytesContents: values.map((t) => utf8.encode(t)) } };
}
function output(reply, name) {
  const i = reply.outputs.findIndex((o) => o.name === name);
  const raw = reply.rawOutputContents[i];
  if (i < 0 || !raw) throw new Error(`the reply has no ${name}`);
  return { dv: new DataView(raw.buffer, raw.byteOffset, raw.byteLength), shape: reply.outputs[i].shape.map(Number), datatype: reply.outputs[i].datatype };
}
function role(bundle, r) {
  const b = caps2?.bundles.find((x) => x.name === bundle);
  return b?.roles.includes(r) ? { prompt_role: param2({ case: "stringParam", value: r }) } : {};
}
async function embed(model3, query, passages) {
  const out = $("sem-sim");
  const q2 = await inference.modelInfer({ modelName: model3, parameters: role(model3, "PROMPT_QUERY"), inputs: [texts("texts", [query])] });
  const p = await inference.modelInfer({ modelName: model3, parameters: role(model3, "PROMPT_DOCUMENT"), inputs: [texts("texts", passages)] });
  const qv = vectorsOf(q2, 1)[0];
  const pv = vectorsOf(p, passages.length);
  const sim = matrix(pv);
  const k = Math.max(1, parseInt(input("sem-k").value, 10) || 3);
  const near = pv.map((v, i) => ({ i, s: cosine(qv, v) })).sort((a, b) => b.s - a.s);
  out.replaceChildren(
    el("h3", { text: `Nearest neighbours (${model3})` }),
    table(["rank", "passage", "cosine"], near.slice(0, k).map((n2, r) => [String(r + 1), el("span", { class: "quote", title: passages[n2.i], text: `#${n2.i + 1} ${short(passages[n2.i], 60)}` }), n2.s.toFixed(4)])),
    take(`Nearest neighbours ${model3}`, () => [["rank", "passage number", "passage", "cosine"], ...near.slice(0, k).map((n2, r) => [String(r + 1), String(n2.i + 1), passages[n2.i], n2.s.toFixed(6)])]),
    el("h3", { text: "Passage similarity" }),
    simTable(passages.map((t) => ({ short: short(t, 22), full: t })), sim, `Passage similarity ${model3}`)
  );
}
async function rerank(model3, query, passages) {
  const meta = await inference.modelMetadata({ name: model3 });
  const limits = ["model_info.max_batch", "session_info.max_batch"].map((k) => parseInt(meta.properties[k] ?? "", 10)).filter((n2) => n2 > 0);
  const batch = limits.length ? Math.min(...limits) : passages.length;
  const logits = [];
  for (let at = 0; at < passages.length; at += batch) {
    const part3 = passages.slice(at, at + batch);
    const r = await inference.modelInfer({ modelName: model3, inputs: [texts("query", [query]), texts("passages", part3)] });
    const { dv } = output(r, "scores");
    part3.forEach((_, i) => logits.push(dv.getFloat32(i * 4, true)));
  }
  const scored2 = logits.map((s2, i) => ({ i, s: s2 })).sort((a, b) => b.s - a.s);
  $("sem-rerank-out").replaceChildren(
    el("h3", { text: `Reranked (${model3})` }),
    el("p", { class: "muted", text: "Relevance logits from the cross-encoder, one per (query, passage) pair; higher is more relevant." }),
    table(["rank", "passage", "logit", "sigmoid"], scored2.map((x, r) => [String(r + 1), el("span", { class: "quote", title: passages[x.i], text: `#${x.i + 1} ${short(passages[x.i], 60)}` }), x.s.toFixed(4), (1 / (1 + Math.exp(-x.s))).toFixed(4)])),
    take(`Reranked ${model3}`, () => [["rank", "passage number", "passage", "logit", "sigmoid"], ...scored2.map((x, r) => [String(r + 1), String(x.i + 1), passages[x.i], x.s.toFixed(6), (1 / (1 + Math.exp(-x.s))).toFixed(6)])])
  );
}
async function answer2(model3, question, context) {
  const topK = Math.max(1, parseInt(input("sem-topk").value, 10) || 3);
  const r = await inference.modelInfer({
    modelName: model3,
    parameters: { top_k: param2({ case: "int64Param", value: BigInt(topK) }) },
    inputs: [texts("question", [question]), texts("context", [context])]
  });
  const spans = output(r, "spans");
  const scores = output(r, "scores");
  const probs = output(r, "probabilities");
  const bytes4 = utf8.encode(context);
  const dec6 = new TextDecoder();
  const rows4 = [];
  for (let i = 0; i < spans.shape[0]; i++) {
    const [s2, e] = [spans.dv.getInt32(i * 8, true), spans.dv.getInt32(i * 8 + 4, true)];
    rows4.push([String(i + 1), el("span", { class: "quote", text: dec6.decode(bytes4.subarray(s2, e)) }), `${s2}..${e}`, scores.dv.getFloat64(i * 8, true).toFixed(3), probs.dv.getFloat64(i * 8, true).toFixed(4)]);
  }
  const p = r.parameters;
  const abstained = p.abstained?.parameterChoice.case === "boolParam" && p.abstained.parameterChoice.value;
  const nullP = p.null_probability?.parameterChoice.case === "doubleParam" ? p.null_probability.parameterChoice.value : NaN;
  $("sem-qa-out").replaceChildren(
    el("h3", { text: `Answers (${model3})` }),
    el("p", { class: abstained ? "error" : "muted", text: `${abstained ? "The model abstains: no answer clears the null score." : "Spans in the passages, as UTF-8 byte offsets."}${Number.isNaN(nullP) ? "" : ` No-answer probability ${nullP.toFixed(4)}.`}` }),
    rows4.length ? table(["#", "answer", "bytes", "score", "probability"], rows4) : el("p", { class: "muted", text: "No span." })
  );
}
async function run3() {
  const note5 = $("sem-note");
  const query = input("sem-query").value.trim();
  const passages = $("sem-passages").value.split("\n").map((t) => t.trim()).filter((t) => t.length);
  const [e, rr, qa] = [select3("sem-embed").value, select3("sem-rerank").value, select3("sem-qa").value];
  for (const id of ["sem-sim", "sem-rerank-out", "sem-qa-out"]) $(id).replaceChildren();
  if (!query || !passages.length) return say(note5, "Enter a query and at least one passage.", "error");
  if (!e && !rr && !qa) return say(note5, "Pick at least one model.", "error");
  say(note5, "Running\u2026", "busy");
  const jobs = [
    [e, "sem-sim", () => embed(e, query, passages)],
    [rr, "sem-rerank-out", () => rerank(rr, query, passages)],
    [qa, "sem-qa-out", () => answer2(qa, query, passages.join("\n"))]
  ];
  await Promise.all(
    jobs.filter(([m]) => m).map(([, box6, job]) => job().catch((err) => $(box6).replaceChildren(failed(explain(err)))))
  );
  say(note5, "");
  reveal($("sem-sim").parentElement);
}
function init14() {
  const go2 = $("sem-run");
  go2.addEventListener("click", () => void busy(go2, run3));
  const kinds2 = [["sem-embed", "TASK_EMBED", "embedding model"], ["sem-rerank", "TASK_RERANK", "reranker"], ["sem-qa", "TASK_EXTRACTIVE_QA", "QA model"]];
  const served2 = () => {
    for (const [id, task, what] of kinds2) {
      const names2 = caps2?.bundles.filter((b) => b.task === task).map((b) => b.name) ?? [];
      if (id !== "sem-embed") $(`${id}-pick`).hidden = names2.length === 0;
      if (id === "sem-qa") $("sem-topk-pick").hidden = names2.length === 0;
      if (!names2.length) {
        options(select3(id), [], void 0, whyNone(what));
        continue;
      }
      const first = !select3(id).dataset.filled;
      options(select3(id), ["", ...names2], ["none", ...names2]);
      select3(id).dataset.filled = "yes";
      if (first && !offered(recall(id), ["", ...names2])) select3(id).value = names2[0];
    }
  };
  onReset("semantic", () => {
    for (const [id, task] of kinds2) {
      const first = caps2?.bundles.find((b) => b.task === task)?.name;
      if (first) select3(id).value = first;
    }
  });
  onCapabilities((c) => {
    caps2 = c;
    say($("sem-note"), "");
    served2();
  });
  onReachable(() => {
    if (!caps2) served2();
  });
  onCapabilitiesFailed((err) => {
    served2();
    if (reachable() === false) say($("sem-note"), "");
    else say($("sem-note"), explain(err));
  });
}

// demo/web/src/tabs/server.ts
init_esm2();
init_act();
init_dom();
init_rpc();
init_permit();

// demo/web/src/loadterms.ts
init_esm2();
function licencesToAccept(e) {
  if (!(e instanceof ConnectError) || e.code !== Code.FailedPrecondition) return [];
  const raw = e.metadata.get("turbo-licence");
  if (!raw) return [];
  return raw.split(",").map((v) => v.trim()).filter((v) => v !== "").map((v) => {
    try {
      return decodeURIComponent(v);
    } catch {
      return v;
    }
  });
}
function allAccepted(ticked) {
  return ticked.length > 0 && ticked.every(Boolean);
}

// demo/web/src/tabs/server.ts
init_turbo_analysis_pb();
var EVERY_MS = 1e4;
var checking = null;
function unreached(e) {
  const c = ConnectError.from(e).code;
  return c !== Code.Unauthenticated && c !== Code.PermissionDenied;
}
async function check(signal) {
  const s2 = $("server");
  try {
    const [live, ready, meta] = await Promise.all([
      inference.serverLive({}, { signal }),
      inference.serverReady({}, { signal }),
      inference.serverMetadata({}, { signal })
    ]);
    if (signal.aborted) return;
    const state = ready.ready ? "ready" : live.live ? "live, still loading" : "not live";
    s2.textContent = `${meta.name || "server"} ${meta.version}: ${state}`;
    s2.className = ready.ready ? "muted status up" : "muted status";
    setStatus(true, ready.ready);
  } catch (e) {
    if (signal.aborted) return;
    if (unreached(e)) {
      s2.textContent = "server not reachable";
      s2.className = "error status down";
      $("down-why").textContent = describe(e);
      setStatus(false, false);
    } else {
      s2.textContent = describe(e);
      s2.className = "error status";
      setStatus(true, false);
    }
  }
}
function status(credentialsChanged = false) {
  if (checking && !credentialsChanged) return checking.done;
  checking?.controller.abort();
  const controller = new AbortController();
  const done = check(controller.signal).finally(() => {
    if (!controller.signal.aborted) checking = null;
  });
  checking = { controller, done };
  return done;
}
function watch2() {
  setInterval(() => {
    if (!document.hidden) void status();
  }, EVERY_MS);
  addEventListener("focus", () => void status());
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) void status();
  });
  const retry = $("down-retry");
  retry.addEventListener("click", () => void busy(retry, status));
  onReachable((up) => $("down").hidden = up);
  onServed(() => void reload());
}
function renderCapabilities(c) {
  const box6 = $("server-caps");
  const bundles2 = table(
    ["name", "task", "model", "widths", "context", "text budget", "batch", "roles", ""],
    c.bundles.map((b) => [
      b.name,
      plain2(b.task, "TASK_"),
      b.model ? `${b.model.id}@${b.model.revision}` : "",
      b.widths.join(", "),
      String(b.contextLimit),
      b.truncateLimit ? String(b.truncateLimit) : "",
      String(b.batchLimit),
      b.roles.map((r) => plain2(r, "PROMPT_")).join(", "),
      unloadButton(b.name)
    ])
  );
  const profiles2 = table(
    ["profile", "version", "steps", "layers", "needs"],
    c.profiles.map((p) => [p.name, p.version, p.steps.join(" \u2192 "), p.layers.join(", "), p.requiredBundles.join(", ")])
  );
  const l = c.server;
  const limits = l ? el("p", { class: "muted", text: `At most ${l.maxLoadedModels} served models and ${l.maxSessionsPerModel} sessions per model.` }) : "";
  box6.replaceChildren(el("h3", { text: "Bundles" }), bundles2, limits, el("h3", { text: "Analysis profiles" }), profiles2);
}
function unloadButton(name) {
  return confirmed("Unload", `Unload ${name}?`, async () => {
    await analysis.unloadBundle({ name });
    say($("server-load-note"), `Unloaded ${name}.`);
    await reload();
  }, off(AnalysisService.method.unloadBundle));
}
async function reload() {
  try {
    renderCapabilities(await refresh());
  } catch (e) {
    const why = reachable() === false ? "The server is not reachable, so what it serves cannot be listed." : describe(e);
    $("server-caps").replaceChildren(el("p", { class: "error", text: why }));
  }
}
function termsBox(licences, load3) {
  const boxes = licences.map((id) => el("input", { type: "checkbox", "data-licence": id }));
  const go2 = el("button", { type: "button", text: "Load with these terms accepted" });
  const sync = () => go2.disabled = !allAccepted(boxes.map((b) => b.checked));
  for (const b of boxes) b.addEventListener("change", sync);
  sync();
  go2.addEventListener("click", () => void busy(go2, () => load3([...licences])));
  return el(
    "div",
    { id: "server-load-terms", class: "terms", role: "group", "aria-label": "Licence terms to accept" },
    el("p", { text: "This bundle loads only once you accept its licence terms. Read each one, as the message above says where, then tick it. The acceptance holds for this load only and is not recorded." }),
    el(
      "ul",
      {},
      licences.map((id, i) => el("li", {}, el("label", {}, boxes[i], ` I have read the ${id} terms and accept them for this load`)))
    ),
    go2
  );
}
async function load2(ev) {
  ev.preventDefault();
  const note5 = $("server-load-note");
  document.getElementById("server-load-terms")?.remove();
  if (!input("server-load-name").value.trim() || !input("server-load-path").value.trim()) return say(note5, "Name the bundle and give its path on the server.", "error");
  const request = {
    name: input("server-load-name").value.trim(),
    bundle: input("server-load-path").value.trim(),
    sessions: Math.max(1, parseInt(input("server-load-sessions").value, 10) || 1),
    selectDevice: input("server-load-select").checked
  };
  const send = async (acceptLicences) => {
    say(note5, "Loading\u2026", "busy");
    try {
      const r = await analysis.loadBundle({ ...request, acceptLicences });
      document.getElementById("server-load-terms")?.remove();
      say(note5, `Loaded ${r.capabilities?.name ?? ""} (${r.capabilities?.task ?? ""}).`);
      await reload();
    } catch (e) {
      document.getElementById("server-load-terms")?.remove();
      say(note5, explain(e));
      const asked3 = licencesToAccept(e);
      if (asked3.length > 0) note5.after(termsBox(asked3, send));
    }
  };
  await busy(submitter(ev), () => send([]));
}
function init15() {
  const t = input("token");
  t.value = token();
  t.addEventListener("change", () => {
    setToken(t.value.trim());
    void status(true);
    void permits().then(reload);
  });
  $("server-load").addEventListener("submit", load2);
  lock($("server-load"), AnalysisService.method.loadBundle);
  watch2();
  void status();
}

// demo/web/src/tabs/vocabulary.ts
init_turbo_vocabulary_pb();
init_act();
init_dom();
init_permit();
init_rpc();
init_sha256();
var inFlight = /* @__PURE__ */ new Set();
var select4 = (id) => $(id);
async function stoppable2(job) {
  const ac = new AbortController();
  inFlight.add(ac);
  try {
    await job(ac.signal);
  } finally {
    inFlight.delete(ac);
  }
}
function stop5() {
  for (const ac of inFlight) ac.abort();
  inFlight.clear();
}
var stopButton = () => $("vocab-stop");
function actions(id) {
  const get = el("button", { type: "button", text: "Download" });
  get.addEventListener("click", () => void busy(get, () => stoppable2((signal) => fetchArtifact(id, signal)), stopButton()));
  const del = confirmed("Delete", `Delete ${id}?`, async () => {
    const note5 = $("vocab-note");
    say(note5, "");
    try {
      await vocabulary.deleteVocabularyArtifact({ artifactId: id });
    } catch (e) {
      say(note5, describe(e), "error");
    } finally {
      await list4();
    }
  }, off(TurboVocabularyService.method.deleteVocabularyArtifact));
  return el("span", {}, get, " ", del);
}
var freshList3 = latest();
async function list4() {
  const mine = freshList3();
  const box6 = $("vocab-lists");
  try {
    const [f, d, v] = await Promise.all([vocabulary.listDictionaryFormats({}), vocabulary.listDictionaries({}), vocabulary.listVocabularies({})]);
    if (!mine()) return;
    const importable = f.formats.filter((x) => x.importable);
    options(select4("vocab-format"), importable.map((x) => x.formatId), importable.map((x) => `${x.formatId}: ${x.description}`), "the server imports no format");
    options(select4("vocab-seed"), ["", ...d.dictionaries.map((x) => x.artifactId)], ["no seed dictionary", ...d.dictionaries.map((x) => x.name || x.artifactId)]);
    const l = f.limits;
    box6.replaceChildren(
      l ? el("p", {
        class: "muted",
        text: l.store ? `Store on${l.admin ? ", writable" : ", read only"}. Dictionaries up to ${size(l.maxDictionaryUploadBytes)}, learning up to ${size(l.maxLearnBytes)}, n-grams up to ${l.maxNgramSize}.` : "The server keeps no vocabulary store."
      }) : "",
      el("h3", { text: "Dictionaries" }),
      table(
        ["name", "format", "language", "entries", "size", "artifact", ""],
        d.dictionaries.map((x) => [x.name, x.formatId, x.language, String(x.entryCount), size(x.byteSize), x.artifactId, actions(x.artifactId)])
      ),
      el("h3", { text: "Vocabularies" }),
      table(
        ["artifact", "language", "documents", "tokens", "terms", "n-grams", "size", ""],
        v.vocabularies.map((x) => [x.artifactId, x.language, String(x.documents), String(x.tokens), String(x.termCount), String(x.ngramCount), size(x.byteSize), actions(x.artifactId)])
      )
    );
  } catch (e) {
    if (!mine()) return;
    const down2 = reachable() === false;
    for (const id of ["vocab-format", "vocab-seed"]) options(select4(id), [], void 0, down2 ? "the server is not reachable" : "the store could not be listed");
    box6.replaceChildren(el("p", { class: "error", text: down2 ? "The server is not reachable, so its store cannot be listed." : describe(e) }));
  }
}
async function importDictionary(ev) {
  ev.preventDefault();
  const note5 = $("vocab-note");
  const file = input("vocab-file").files?.[0];
  if (!file) {
    say(note5, "Pick a dictionary file.", "error");
    return;
  }
  await busy(submitter(ev), () => stoppable2(async (signal) => {
    try {
      const sha = await sha256Blob(file, (done) => say(note5, `Hashing ${size(done)} of ${size(file.size)}\u2026`, "busy"));
      const d = await put2(
        TurboVocabularyService.method.importDictionary,
        importBody(
          {
            formatId: select4("vocab-format").value,
            language: input("vocab-language").value.trim(),
            name: input("vocab-name").value.trim() || file.name,
            byteSize: BigInt(file.size),
            sha256: sha,
            hasHeaderRow: input("vocab-header").checked
          },
          file
        ),
        signal,
        sending(note5, file.name)
      );
      say(note5, `Imported ${d.name || d.artifactId}: ${d.entryCount} entries.`);
      await list4();
    } catch (e) {
      say(note5, explain(e));
    }
  }), stopButton());
}
async function learn(ev) {
  ev.preventDefault();
  const note5 = $("vocab-note");
  const typed2 = document.getElementById("vocab-docs").value.split("\n\n").map((t) => t.trim()).filter((t) => t.length);
  const docs = [...typed2, ...[...input("vocab-learn-files").files ?? []]];
  if (!docs.length) {
    say(note5, "Type documents (a blank line between) or pick files.", "error");
    return;
  }
  const language = input("vocab-learn-language").value.trim();
  if (input("vocab-stopwords").checked && !language) {
    say(note5, "Dropping stopwords needs a language, such as en: the server drops that language's bundled list.", "error");
    return;
  }
  await busy(submitter(ev), () => stoppable2(async (signal) => {
    try {
      const body2 = learnBody(
        {
          language,
          minTermFrequency: parseInt(input("vocab-min-tf").value, 10) || 1,
          maxTerms: parseInt(input("vocab-max-terms").value, 10) || 0,
          lowercase: input("vocab-lowercase").checked,
          filterStopwords: input("vocab-stopwords").checked,
          includeNgrams: input("vocab-ngrams").checked,
          minNgramSize: 2,
          maxNgramSize: 3,
          dictionaryArtifactId: select4("vocab-seed").value
        },
        docs
      );
      const v = await put2(TurboVocabularyService.method.learnVocabulary, body2, signal, sending(note5, count(docs.length, "document")));
      say(note5, `Learned ${v.artifactId}: ${v.termCount} terms and ${v.ngramCount} n-grams from ${v.documents} documents.`);
      await list4();
    } catch (e) {
      say(note5, explain(e));
    }
  }), stopButton());
}
async function fetchArtifact(id, signal) {
  const note5 = $("vocab-note");
  const parts = [];
  let name = id;
  let got = 0;
  try {
    for await (const c of vocabulary.downloadVocabulary({ artifactId: id }, { signal })) {
      const f = c.frame;
      if (f.case === "dictionary") name = `${f.value.name || id}.dictionary`;
      else if (f.case === "vocabulary") name = `${id}.vocabulary`;
      else if (f.case === "data") {
        parts.push(f.value);
        got += f.value.length;
        say(note5, `Downloading ${name}: ${size(got)}\u2026`, "busy");
      }
    }
    download(name, parts, "application/octet-stream");
    say(note5, `Downloaded ${name}, ${size(got)}.`);
  } catch (e) {
    say(note5, explain(e));
  }
}
function init16() {
  $("vocab-import").addEventListener("submit", importDictionary);
  $("vocab-learn").addEventListener("submit", learn);
  lock($("vocab-import"), TurboVocabularyService.method.importDictionary);
  lock($("vocab-learn"), TurboVocabularyService.method.learnVocabulary);
  const again = $("vocab-refresh");
  again.addEventListener("click", () => void busy(again, list4));
  onServed(() => void list4());
  onChange(() => void list4());
  $("vocab-stop").addEventListener("click", stop5);
}

// demo/web/src/tabs/wire.ts
init_act();
init_dom();

// demo/web/src/graphwire.ts
var MAGIC = "TGRF";
var FORMAT_VERSION = 3;
var LISTED2 = 64;
var WireError = class extends Error {
  constructor(message, at) {
    super(`${message} at byte ${at}`);
    this.at = at;
  }
  at;
};
var Cursor = class {
  constructor(buf) {
    this.buf = buf;
    this.dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  buf;
  at = 0;
  dv;
  utf8 = new TextDecoder("utf-8", { fatal: true });
  take(n2) {
    if (this.at + n2 > this.buf.length) throw new WireError("truncated", this.at);
    const out = this.buf.subarray(this.at, this.at + n2);
    this.at += n2;
    return out;
  }
  u8() {
    return this.take(1)[0];
  }
  u16() {
    const v = this.dv.getUint16(this.at, true);
    this.take(2);
    return v;
  }
  u32() {
    if (this.at + 4 > this.buf.length) throw new WireError("truncated", this.at);
    const v = this.dv.getUint32(this.at, true);
    this.at += 4;
    return v;
  }
  u64() {
    if (this.at + 8 > this.buf.length) throw new WireError("truncated", this.at);
    const v = this.dv.getBigUint64(this.at, true);
    this.at += 8;
    return v;
  }
  str() {
    const start3 = this.at;
    const b = this.take(this.u32());
    try {
      return this.utf8.decode(b);
    } catch {
      throw new WireError("a string that is not UTF-8", start3);
    }
  }
};
function part(c, name, read) {
  const at = c.at;
  const r = read(c);
  return { name, at, len: c.at - at, ...r };
}
function str(c, name) {
  return part(c, name, (c2) => ({ value: c2.str() }));
}
function tagError(c, what, tag) {
  return new WireError(`${what} tag of ${tag}`, c.at - 1);
}
function layerRef(c, name) {
  return part(c, name, (c2) => ({ value: `${c2.str()}#${c2.str()}` }));
}
function edits(c, name) {
  return part(c, name, (c2) => {
    const n2 = c2.u32();
    const parts = [];
    for (let i = 0; i < n2; i++) {
      const at = c2.at;
      const [ps, pe, cs, ce] = [c2.u32(), c2.u32(), c2.u32(), c2.u32()];
      if (i < LISTED2) parts.push({ name: `edit ${i}`, at, len: 16, value: `${ps}..${pe} \u2192 ${cs}..${ce}` });
    }
    return { value: `${n2} edits${n2 > LISTED2 ? `, first ${LISTED2} listed` : ""}`, parts };
  });
}
function error(c) {
  return part(c, "error", (c2) => {
    const tag = c2.u8();
    const one2 = (kind, parts) => ({ value: kind, parts });
    switch (tag) {
      case 0:
        return one2("missing", [layerRef(c2, "layer")]);
      case 1:
        return one2("duplicate", [layerRef(c2, "layer")]);
      case 2:
        return one2("clash", [layerRef(c2, "layer")]);
      case 3:
        return one2("bounds", [layerRef(c2, "layer"), str(c2, "view"), str(c2, "detail")]);
      case 4:
        return one2("misaligned", [layerRef(c2, "layer"), layerRef(c2, "anchor"), u32(c2, "len"), u32(c2, "anchor len")]);
      case 5:
        return one2("unaligned", [layerRef(c2, "layer"), layerRef(c2, "on"), str(c2, "read")]);
      case 6:
        return one2("invalid", [layerRef(c2, "layer"), str(c2, "detail")]);
      case 7:
        return one2("pipeline", [str(c2, "detail")]);
      case 8:
        return one2("annotator", [str(c2, "annotator"), str(c2, "detail")]);
      case 9:
        return one2("skipped", [str(c2, "reason")]);
      case 10:
        return one2("offset", [
          part(c2, "unit", (c3) => {
            const u = c3.u8();
            if (u > 1) throw tagError(c3, "an offset unit", u);
            return { value: u === 0 ? "utf16" : "code point" };
          }),
          u32(c2, "at"),
          part(c2, "reason", (c3) => {
            const r = c3.u8();
            if (r === 0) return { value: `past end, len ${c3.u32()}` };
            if (r === 1) return { value: "inside a character" };
            throw tagError(c3, "an offset reason", r);
          })
        ]);
      case 11:
        return one2("source", [
          part(c2, "reason", (c3) => {
            const r = c3.u8();
            if (r === 0) return { value: `too long, ${c3.u64()} bytes` };
            if (r === 1) return { value: `misaligned: ${c3.str()}` };
            throw tagError(c3, "a source error", r);
          })
        ]);
      case 12:
        return one2("over limit", [str(c2, "annotator"), str(c2, "limit"), u32(c2, "max"), u32(c2, "got")]);
      default:
        throw tagError(c2, "an error", tag);
    }
  });
}
function u32(c, name) {
  return part(c, name, (c2) => ({ value: String(c2.u32()) }));
}
function status2(c) {
  return part(c, "status", (c2) => {
    const tag = c2.u8();
    if (tag === 0) return { value: "complete" };
    if (tag === 1) return { value: `skipped: ${c2.str()}` };
    if (tag === 2) return { value: "failed", parts: [error(c2)] };
    throw tagError(c2, "a status", tag);
  });
}
function option(c, name, what, read) {
  return part(c, name, (c2) => {
    const tag = c2.u8();
    if (tag === 0) return { value: "none" };
    if (tag === 1) return read(c2);
    throw tagError(c2, what, tag);
  });
}
function refs(c, name) {
  return part(c, name, (c2) => {
    const n2 = c2.u32();
    const parts = [];
    for (let i = 0; i < n2; i++) parts.push(layerRef(c2, `${name} ${i}`));
    return { value: parts.map((p) => p.value).join(", ") || "none", parts };
  });
}
function digest(c, name) {
  return option(c, name, "a digest", (c2) => {
    const b = c2.take(32);
    let s2 = "";
    for (const x of b) s2 += x.toString(16).padStart(2, "0");
    return { value: s2 };
  });
}
function provenance(c) {
  return part(c, "provenance", (c2) => {
    let hasDigests = false;
    const parts = [
      str(c2, "annotator"),
      str(c2, "version"),
      part(c2, "config", (c3) => ({ value: c3.u64().toString(16).padStart(16, "0") })),
      option(c2, "model", "a model", (c3) => ({ parts: [str(c3, "id"), str(c3, "revision"), str(c3, "sha256")] })),
      part(c2, "execution", (c3) => {
        const raw = c3.u8();
        hasDigests = (raw & 128) !== 0;
        const tag = raw & 127;
        if (tag === 0) return { value: "none" };
        if (tag === 1) return { parts: [str(c3, "backend"), str(c3, "device"), str(c3, "precision")] };
        throw tagError(c3, "an execution", raw);
      }),
      refs(c2, "reads"),
      refs(c2, "on")
    ];
    if (hasDigests) {
      parts.push(digest(c2, "provenance digest"), digest(c2, "input snapshot"));
    }
    return { value: `${parts[0].value} ${parts[1].value}`, parts };
  });
}
function sized(c, name) {
  return part(c, name, (c2) => {
    const n2 = c2.u32();
    c2.take(n2);
    return { value: `${n2} bytes` };
  });
}
function walkGraph(bytes4) {
  const c = new Cursor(bytes4);
  const parts = [];
  parts.push(
    part(c, "magic", (c2) => {
      const m = String.fromCharCode(...c2.take(4));
      if (m !== MAGIC) throw new WireError("not a document graph (bad magic)", 0);
      return { value: m };
    })
  );
  parts.push(
    part(c, "format version", (c2) => {
      const v = c2.u16();
      if (v !== FORMAT_VERSION) throw new WireError(`format version ${v}, not ${FORMAT_VERSION}`, 4);
      return { value: String(v) };
    })
  );
  parts.push(sized(c, "source bytes"));
  parts.push(part(c, "source text", (c2) => ({ value: `${c2.str().length} UTF-16 units` })));
  parts.push(option(c, "source alignment", "an alignment", (c2) => ({ parts: [edits(c2, "edits")] })));
  parts.push(
    part(c, "views", (c2) => {
      const n2 = c2.u32();
      const views2 = [];
      for (let i = 0; i < n2; i++) {
        views2.push(
          part(c2, `view ${i}`, (c3) => {
            const p = [
              str(c3, "instance"),
              status2(c3),
              provenance(c3),
              option(c3, "parent", "a parent", (c4) => ({ value: c4.str() })),
              option(c3, "text", "a text", (c4) => ({ value: `${c4.str().length} UTF-16 units` })),
              edits(c3, "edits")
            ];
            return { value: p[0].value, parts: p };
          })
        );
      }
      return { value: `${n2} views`, parts: views2 };
    })
  );
  parts.push(
    part(c, "layers", (c2) => {
      const n2 = c2.u32();
      const layers = [];
      for (let i = 0; i < n2; i++) {
        layers.push(
          part(c2, `layer ${i}`, (c3) => {
            const p = [
              str(c3, "layer"),
              str(c3, "instance"),
              part(c3, "schema", (c4) => ({ value: String(c4.u16()) })),
              u32(c3, "items"),
              status2(c3),
              provenance(c3),
              option(c3, "body", "a body", (c4) => {
                const n3 = c4.u32();
                c4.take(n3);
                return { value: `${n3} bytes` };
              })
            ];
            return { value: `${p[0].value}#${p[1].value}`, parts: p };
          })
        );
      }
      return { value: `${n2} layers`, parts: layers };
    })
  );
  if (c.at !== bytes4.length) throw new WireError(`${bytes4.length - c.at} trailing bytes`, c.at);
  return { name: "document graph", at: 0, len: bytes4.length, value: `format ${FORMAT_VERSION}`, parts };
}
function hex(bytes4, p, n2 = 32) {
  const b = bytes4.subarray(p.at, p.at + Math.min(p.len, n2));
  let s2 = "";
  for (const x of b) s2 += (s2 ? " " : "") + x.toString(16).padStart(2, "0");
  return p.len > n2 ? `${s2} \u2026` : s2;
}

// demo/web/src/learn/figures/wire.ts
init_dom();
function bar2(p, total) {
  const pct = total ? 100 * p.len / total : 0;
  return el("span", { class: "share", title: `${pct.toFixed(1)}%` }, el("span", { style: `width: ${pct.toFixed(2)}%` }));
}
function tree(bytes4, p, total) {
  const line2 = el(
    "span",
    { class: "wire", title: `bytes ${p.at}..${p.at + p.len}: ${hex(bytes4, p)}` },
    el("b", { text: p.name }),
    p.value ? el("span", { class: "muted", text: ` ${p.value}` }) : "",
    el("span", { class: "size", text: size(p.len) }),
    bar2(p, total)
  );
  if (!p.parts?.length) return el("div", { class: "leaf" }, line2);
  return el("details", {}, el("summary", {}, line2), el("div", { class: "kids" }, p.parts.map((c) => tree(bytes4, c, total))));
}
function wireTree(graph) {
  const g = walkGraph(graph);
  const layers = g.parts?.find((p) => p.name === "layers")?.parts ?? [];
  const bodies = layers.reduce((n2, l) => n2 + (l.parts?.find((p) => p.name === "body")?.len ?? 0), 0);
  return [
    el("p", { class: "muted", text: `${size(graph.length)} in all, ${size(bodies)} of it layer bodies. Open a part for its fields; hover for its offsets and first bytes.` }),
    el("div", { class: "kids top" }, (g.parts ?? []).map((p) => tree(graph, p, g.len)))
  ];
}

// demo/web/src/tabs/wire.ts
init_rpc();
var box5 = () => $("wire-out");
var note4 = () => $("wire-note");
function render6() {
  const d = doc();
  if (!d) return void box5().replaceChildren(el("p", { class: "muted", text: "Analyze a document or open a graph file." }));
  try {
    box5().replaceChildren(...wireTree(d.graph));
  } catch (e) {
    const where2 = e instanceof WireError ? ` (byte ${e.at})` : "";
    box5().replaceChildren(el("p", { class: "error", text: `${e instanceof Error ? e.message : String(e)}${where2}` }));
  }
}
async function roundTrip() {
  const d = doc();
  if (!d) return say(note4(), "Analyze a document or open a graph file.", "error");
  try {
    const r = await analysis.roundTripDocumentGraph({ graph: d.graph });
    const same = r.graph.length === d.graph.length && r.graph.every((b, i) => b === d.graph[i]);
    say(note4(), `The server re-exported ${size(r.graph.length)}, ${r.layers.length} layers and ${r.views.length} views: ${same ? "byte for byte the same" : "different bytes"}.`, same ? "" : "error");
  } catch (e) {
    say(note4(), explain(e));
  }
}
var freshImport = latest();
async function open(f, status3) {
  const current3 = freshImport();
  try {
    const graph = new Uint8Array(await f.arrayBuffer());
    const r = await analysis.roundTripDocumentGraph({ graph });
    if (!current3()) return;
    setDoc({ graph, views: r.views, source: r.sourceText, vectors: hasVectors(r.layers) });
    say(status3, `Opened ${f.name}: ${r.layers.length} layers, ${r.views.length} views.`);
  } catch (e) {
    if (current3()) say(status3, explain(e));
  }
}
function init17() {
  const again = lazy($("analyze-wire"), render6);
  onDoc(() => again());
  const go2 = $("wire-roundtrip");
  go2.addEventListener("click", () => void busy(go2, roundTrip));
  for (const id of ["wire", "relationships"]) {
    const field3 = input(id + "-file");
    field3.addEventListener("change", () => {
      const file = field3.files?.[0];
      field3.value = "";
      if (file) void open(file, $(id + "-note"));
    });
  }
  $("wire-save").addEventListener("click", () => {
    const d = doc();
    if (d) download("document.graph", [d.graph], "application/octet-stream");
  });
}

// demo/web/src/main.ts
init_keep();

// demo/web/src/learn/boot.ts
init_dom();
init_rpc();

// demo/web/src/learn/contract.ts
function recipe(r) {
  return r;
}
function linesOf(text) {
  return text.split("\n").map((line2) => line2.trim()).filter(Boolean);
}
function textLines(text) {
  const out = [];
  let blank2 = "";
  for (const line2 of text.split("\n")) {
    if (line2.trim()) {
      out.push(blank2 + line2);
      blank2 = "";
    } else if (out.length) out[out.length - 1] += `\\u{A}${line2}`;
    else blank2 += `${line2}\\u{A}`;
  }
  return out;
}
function path2(method) {
  return `/${method.parent.typeName}/${method.name}`;
}
function settingsOf(attributes, over = {}) {
  const all = valuesOf(attributes, over);
  return { one: (key4) => all.get(key4)?.[0], all: (key4) => all.get(key4) ?? [] };
}
function valuesOf(attributes, over) {
  const all = /* @__PURE__ */ new Map();
  for (const a of attributes) if (a.name.startsWith("data-set-")) all.set(a.name.slice(9), a.value.split("\n"));
  for (const [key4, values] of Object.entries(over)) all.set(key4, values);
  return all;
}
function commandOf(name, attributes, over = {}) {
  let out = `cargo run -p turbo-manual-examples --example ${name} --`;
  for (const [key4, values] of valuesOf(attributes, over)) {
    for (const value of values) out += ` --${key4} '${value.replaceAll("'", "'\\''")}'`;
  }
  return out;
}
async function each(items, bring, broken2) {
  for (const item of items) {
    try {
      await bring(item);
    } catch (e) {
      broken2(item, e instanceof Error ? e.message : String(e));
    }
  }
}

// demo/web/src/learn/devices.ts
init_turbo_analysis_pb();
init_dom();
var BACKEND = {
  [1 /* CPU */]: "CPU",
  [2 /* CUDA */]: "CUDA",
  [3 /* LEVELZERO */]: "Intel Level Zero",
  [4 /* METAL */]: "Apple Metal",
  [5 /* HAILO */]: "Hailo",
  [6 /* NPU */]: "Intel NPU"
};
var KIND = {
  [1 /* CPU */]: "CPU",
  [2 /* GPU */]: "GPU",
  [3 /* IGPU */]: "integrated GPU",
  [4 /* NPU */]: "NPU"
};
function backendName(backend) {
  return BACKEND[backend] ?? "an unknown backend";
}
function deviceLines(served2) {
  return served2.devices.map((d) => {
    const parts = [d.deviceName || `device ${d.ordinal}`];
    if (KIND[d.kind] && KIND[d.kind] !== backendName(d.backend)) parts.push(KIND[d.kind]);
    if (d.arch) parts.push(d.arch);
    if (d.memoryTotal > 0n) parts.push(`${size(d.memoryTotal)} of memory`);
    return `${backendName(d.backend)}: ${parts.join(", ")}`;
  });
}
function absentLines(served2) {
  const out = served2.backends.filter((b) => b.linked && b.probeFailure).map((b) => `${backendName(b.backend)} could not be probed: ${b.probeFailure}`);
  const none = served2.backends.filter((b) => b.linked && !b.devices && !b.probeFailure).map((b) => backendName(b.backend));
  if (none.length) out.push(`No device found for: ${none.join(", ")}.`);
  const left = served2.backends.filter((b) => !b.linked).map((b) => backendName(b.backend));
  if (left.length) out.push(`Not in this build: ${left.join(", ")}.`);
  return out;
}
function where(served2, name) {
  const on = served2?.bundles.find((b) => b.name === name)?.execution;
  if (!on) return "";
  return [BACKEND[on.backend], on.deviceName].filter(Boolean).join(", ");
}

// demo/web/src/learn/needs.ts
init_esm2();
init_errors();
var NO_ANSWER = "The server did not answer, so this lesson's calls cannot run. Start turbo-kserve and load the page again.";
function down(e) {
  if (ConnectError.from(e).code === Code.Unauthenticated) {
    return "This workbench requires a bearer token. Enter it in the Bearer token box at the top of the workbench, then open Learn from there in the same browser tab.";
  }
  return `The workbench couldn't check which models and features are available. ${explain(e).text}`;
}
function loading(asking) {
  const still = "The server is still loading its models.";
  return asking ? `${still} The Run button will be available when the required models are ready.` : `${still} Refresh this page once the models have loaded.`;
}
var headStep = (step) => step.startsWith("turbo-tagger:") || step === "turbo:gliner" || step === "turbo:zero-shot-relations";
function model(requirement) {
  if (requirement === "TASK_EMBED") return "an embedding model (TASK_EMBED)";
  if (requirement.startsWith("TASK_")) return `a model with the ${requirement.slice(5).toLowerCase().replaceAll("_", " ")} task (${requirement})`;
  if (requirement === "embed.sparse") return "an embedding model that gives learned sparse terms (embed.sparse)";
  if (requirement === "head.any") return "a model with a task head (head.any)";
  return `a model with the ${requirement.slice(5)} head (${requirement})`;
}
function lacking(profile, served2) {
  const loaded = served2.bundles;
  return profile.requiredBundles.filter((r) => {
    if (r.startsWith("TASK_")) return !loaded.some((b) => b.task === r);
    if (r === "embed.sparse") return !loaded.some((b) => b.sparseEmbeddings === true);
    if (r === "head.any") return !loaded.some((b) => b.headSteps.length > 0);
    if (r.startsWith("head.")) return !loaded.some((b) => b.headSteps.includes(`turbo-tagger:${r.slice(5)}`));
    return false;
  });
}
var LOAD = "Open the Models tab to check which models are available. If you run the server, load a compatible model with --model bundle=DIR,device=cpu.";
function unmet(need, served2, forwarded, down2 = NO_ANSWER) {
  if (!served2) return down2;
  const name = need.name;
  if (need.kind === "task") {
    const task = `TASK_${name.toUpperCase().replaceAll("-", "_")}`;
    if (served2.bundles.some((b) => b.task === task)) return "";
    if (name === "embed") return `This lesson needs an embedding model. ${LOAD}`;
    return `No loaded model supports the ${name} task. ${LOAD}`;
  }
  if (need.kind === "profile") {
    const profile = served2.profiles.find((p) => p.name === name);
    if (!profile) return `The server has no profile named ${name}. Add it to the server's configuration file (--config) and start the server again.`;
    const lacks = lacking(profile, served2);
    if (!lacks.length) return "";
    return `The profile ${name} needs ${lacks.map(model).join(" and ")}, and none is loaded. ${LOAD}`;
  }
  if (need.kind === "step") {
    if (served2.bundles.some((b) => b.headSteps.includes(name) || name === "turbo-tagger:heads" && b.headSteps.length > 0)) return "";
    if (headStep(name)) return `None of the loaded models supports this operation. It needs the step ${name}. ${LOAD}`;
    const listing = served2.profiles.filter((p) => p.steps.includes(name));
    if (listing.length && !listing.some((p) => !lacking(p, served2).length)) {
      const [first] = listing;
      return `This operation needs the profile ${first.name}, and that profile's models are not loaded: it needs ${lacking(first, served2).map(model).join(" and ")}. It needs the step ${name}. ${LOAD}`;
    }
    return "";
  }
  if (need.kind === "write") {
    const whole2 = name.replace(/^\//, "");
    const is = (path3) => whole2.includes("/") ? path3 === `/${whole2}` : path3.endsWith(`/${whole2}`);
    const answered = served2.methods.find(is);
    if (served2.methods.length && !answered) return `This server cannot run ${whole2}. The running build does not include that call.`;
    const sent2 = (path3) => answered ? path3 === answered : is(path3);
    if (forwarded && !forwarded.some(sent2)) {
      const path3 = (answered ?? whole2).replace(/^\//, "");
      return `The workbench does not forward ${whole2}, a call that changes the server. Start the server with --workbench-allow ${path3} (--allow on turbo-kserve-demo).`;
    }
    return "";
  }
  return `This lesson has an unrecognized requirement "${need.kind} ${name}".`;
}
function missing(needs3, served2, forwarded, down2) {
  const out = [];
  for (const need of needs3) {
    const why = unmet(need, served2, forwarded, down2);
    if (why && !out.includes(why)) out.push(why);
  }
  return out;
}

// demo/web/src/learn/runs/embed.ts
init_esm();
init_dom();
init_open_inference_grpc_pb();

// demo/web/src/learn/figures/similarity.ts
init_dom();
function reading(i, j, cosine2) {
  if (i === j) return `Text ${i + 1} with itself: ${cosine2.toFixed(3)}`;
  return `Text ${i + 1} and text ${j + 1}: cosine ${cosine2.toFixed(3)}`;
}
function shade2(cosine2) {
  return strength(Number.isFinite(cosine2) ? place(cosine2, 0, 1) : 0);
}
function counted(vectors, width) {
  return vectors === 1 ? `1 vector of ${width} numbers.` : `${vectors} vectors of ${width} numbers each.`;
}
function similarity(box6, texts2, vectors) {
  const sim = matrix(vectors);
  const outlined = texts2.length > 2;
  const head2 = el("tr", {}, el("td", {}), texts2.map((_, j) => el("th", { scope: "col", text: `#${j + 1}` })));
  const rows4 = sim.map((row, i) => {
    const top = outlined ? best(sim, i) : -1;
    const cells = row.map(
      (x, j) => el("td", {
        class: j === top ? "cell best" : "cell",
        style: `background: rgba(var(--heat), ${shade2(x).toFixed(3)})`,
        "aria-label": reading(i, j, x) + (j === top ? ", the closest to this text" : ""),
        text: x.toFixed(3)
      })
    );
    return el("tr", {}, el("th", { scope: "row", title: texts2[i], text: `#${i + 1} ${short(texts2[i], 32)}` }), cells);
  });
  const dim = vectors[0]?.length ?? 0;
  box6.replaceChildren(
    el("p", { class: "turbo-note", text: `${counted(vectors.length, dim)} Each cell compares two texts. Darker cells mean higher cosine similarity. A score of 1 means the vectors point in the same direction.${outlined ? " The outline marks the closest match in each row." : ""}` }),
    el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Cosine similarity between the texts" }, el("table", { class: "turbo-matrix" }, head2, rows4))
  );
}

// demo/web/src/learn/runs/embed.ts
function models2(served2) {
  return (served2?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}
function model2(settings, ctx) {
  return settings.one("model") ?? models2(ctx.served)[0] ?? "";
}
function matched(texts2, vectors) {
  const count4 = (n2, what) => `${n2} ${what}${n2 === 1 ? "" : "s"}`;
  if (vectors.length !== texts2.length) throw new Error(`the answer holds ${count4(vectors.length, "vector")} for ${count4(texts2.length, "text")}`);
}
var embed2 = recipe({
  method: GRPCInferenceService.method.modelInfer,
  off(settings, ctx) {
    const [want, served2] = [settings.one("model"), models2(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served2.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    return served2.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  },
  picks(settings, ctx) {
    const texts2 = { kind: "lines", key: "text", label: "Texts, one per line", values: settings.all("text") };
    if (settings.one("model")) return [texts2];
    const options2 = models2(ctx.served).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") }));
    return [{ kind: "choice", key: "model", label: "Model", options: options2 }, texts2];
  },
  request(settings, ctx) {
    const encoder = new TextEncoder();
    const texts2 = settings.all("text");
    return create(ModelInferRequestSchema, {
      modelName: model2(settings, ctx),
      inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts2.length)], contents: { bytesContents: texts2.map((t) => encoder.encode(t)) } }]
    });
  },
  call: (request, ctx) => ctx.clients.inference.modelInfer(request, { signal: ctx.signal }),
  // The Embed tab takes texts one per line, and compares models side by side.
  tab: (settings) => ({ tab: "embed", label: "Embed", fields: { "embed-texts": settings.all("text").join("\n") } }),
  draw(box6, answer3, request, ctx) {
    const decoder = new TextDecoder();
    const texts2 = (request.inputs[0]?.contents?.bytesContents ?? []).map((b) => decoder.decode(b));
    const figure5 = el("div", {});
    const vectors = vectorsOf(answer3);
    matched(texts2, vectors);
    similarity(figure5, texts2, vectors);
    const on = where(ctx.served, request.modelName);
    box6.replaceChildren(el("p", { class: "turbo-note turbo-where", text: on ? `${request.modelName} answered on ${on}.` : `${request.modelName} answered.` }), figure5);
  }
});

// demo/web/src/learn/runs/models.ts
init_esm();
init_esm2();
init_turbo_analysis_pb();
init_turbo_training_pb();
init_turbo_typed_annotations_pb();

// demo/web/src/viz/modeltags.ts
var PENN = {
  CC: "joining word, such as and or but",
  CD: "number",
  DT: "determiner, such as the, a or this",
  EX: "there, as in there is",
  FW: "foreign word",
  IN: "preposition",
  JJ: "adjective",
  JJR: "adjective, comparative, such as bigger",
  JJS: "adjective, superlative, such as biggest",
  LS: "number or letter of a list item",
  MD: "modal verb, such as can or would",
  NN: "noun",
  NNS: "noun, plural",
  NNP: "proper noun",
  NNPS: "proper noun, plural",
  PDT: "word before a determiner, such as all in all the",
  POS: "possessive ending, 's",
  PRP: "personal pronoun",
  PRP$: "possessive pronoun",
  RB: "adverb",
  RBR: "adverb, comparative, such as faster",
  RBS: "adverb, superlative, such as fastest",
  RP: "particle, such as up in give up",
  SYM: "symbol",
  TO: "to",
  UH: "interjection, such as oh",
  VB: "verb, base form",
  VBD: "verb, past tense",
  VBG: "verb, ending in -ing",
  VBN: "verb, past participle",
  VBP: "verb, present tense",
  VBZ: "verb, present tense, after he, she or it",
  WDT: "which or that, opening a clause",
  WP: "who or what",
  WP$: "whose",
  WRB: "when, where, why or how"
};
var RELATIONS = {
  root: "the word the sentence hangs on",
  nsubj: "the subject",
  "nsubj:pass": "the subject of a passive verb",
  "nsubj:outer": "the subject of the outer clause",
  csubj: "a clause that is the subject",
  "csubj:pass": "a clause that is the subject of a passive verb",
  obj: "the object",
  iobj: "the one who receives the object",
  obl: "says when, where or how",
  "obl:agent": "the one who does it, after by",
  "obl:unmarked": "says when, where or how, with no preposition",
  xcomp: "completes the verb and shares its subject",
  ccomp: "a clause that completes the verb",
  advcl: "a clause that says when, why or how",
  advmod: "an adverb: says how, when or how much",
  amod: "an adjective that describes a noun",
  acl: "a clause that describes a noun",
  "acl:relcl": "a clause that describes a noun, after who, which or that",
  nmod: "a noun that describes another noun",
  "nmod:unmarked": "describes a noun, with no preposition",
  "nmod:poss": "the owner",
  nummod: "a number that says how many",
  appos: "another name for the same thing",
  det: "a word such as the, a or this",
  "det:predet": "a word before the determiner, such as all in all the",
  case: "the preposition of its phrase",
  mark: "the word that opens a clause, such as that or because",
  aux: "a helping verb, such as had or would",
  "aux:pass": "the helping verb of a passive",
  cop: "the verb be, between a subject and what it is",
  cc: "the joining word, such as and or but",
  "cc:preconj": "the first of a pair of joining words, such as both in both and",
  conj: "joined to the word above by and, or or but",
  compound: "part of a compound, such as train in train ticket",
  "compound:prt": "the particle of a verb, such as up in give up",
  flat: "part of the same name",
  fixed: "part of a fixed expression, such as of in because of",
  expl: "a stand-in subject, such as it in it rains",
  vocative: "the one who is spoken to",
  discourse: "a word such as oh, well or please",
  parataxis: "a clause that stands beside this one",
  dislocated: "a part moved to the front or the end of its clause",
  list: "another item of a list",
  orphan: "a part whose verb is left out",
  goeswith: "part of a word that was written apart",
  reparandum: "a word the speaker corrected",
  clf: "a counting word",
  punct: "punctuation",
  dep: "a link of no known kind"
};

// demo/web/src/viz/streamstory.ts
function group(n2) {
  const [whole2, part3] = String(Math.abs(n2)).split(".");
  const grouped2 = whole2.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return `${n2 < 0 ? "-" : ""}${grouped2}${part3 === void 0 ? "" : `.${part3}`}`;
}
function counted2(n2, one2, many = `${one2}s`) {
  return `${group(n2)} ${n2 === 1 ? one2 : many}`;
}
function listed2(items) {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}
function steps() {
  const out = [];
  for (let p = 1; p <= 1e9; p *= 10) out.push(p, 2 * p, ...p >= 10 ? [2.5 * p] : [], 5 * p);
  return out;
}
var STEPS = steps();

// demo/web/src/viz/valuestory.ts
var LAYER_OF = {
  number: "turbo:numbers",
  money: "turbo:money",
  quantity: "turbo:quantities",
  temporal: "turbo:temporal",
  time: "turbo:times"
};
var LAYER_ORDER = ["number", "money", "quantity", "temporal", "time"];
var DATE_LAYER = "turbo:document-date";
var enc = new TextEncoder();
var dec = new TextDecoder();
function written(text, s2) {
  return dec.decode(enc.encode(text).subarray(s2.start, s2.end));
}
var big = (v) => v === void 0 ? void 0 : v.toString();
function annotationOf(a) {
  if (!a.spans.length) throw new Error("an annotation has no span");
  const at = { start: a.spans[0].start, end: a.spans[a.spans.length - 1].end };
  const v = a.value;
  const flag = (b) => b ? true : void 0;
  const scale2 = (k) => k ? k : void 0;
  switch (v.case) {
    case "number": {
      const x = v.value;
      return { ...at, value: { case: "number", negative: flag(x.negative), coefficient: x.coefficient, scale: scale2(x.scale), multiplier: x.multiplier, marker: x.marker, notation: x.notation, plainValue: x.plainValue } };
    }
    case "money": {
      const x = v.value;
      return { ...at, value: { case: "money", currency: x.currency, negative: flag(x.negative), coefficient: x.coefficient, scale: scale2(x.scale), plainAmount: x.plainAmount } };
    }
    case "quantity": {
      const x = v.value;
      return { ...at, value: { case: "quantity", unit: x.unit, negative: flag(x.negative), coefficient: x.coefficient, scale: scale2(x.scale), plainValue: x.plainValue, isPercent: flag(x.isPercent) } };
    }
    case "temporal": {
      const x = v.value;
      return { ...at, value: { case: "temporal", granularity: x.granularity, origin: x.origin, iso: x.iso, year: x.year || void 0, period: x.period || void 0, day: x.day || void 0 } };
    }
    case "time": {
      const x = v.value;
      return {
        ...at,
        value: { case: "time", kind: x.kind, grain: x.grain, modifier: x.modifier || void 0, start: big(x.start), end: big(x.end), durationMs: big(x.durationMs), ambiguous: flag(x.ambiguous), timex: x.timex || void 0 }
      };
    }
    default:
      return null;
  }
}
function layer(typed2, id) {
  const all = typed2.layers.filter((l) => l.id === id);
  const one2 = all.find((l) => l.instance === "") ?? all[0];
  return one2 ? one2.annotations : [];
}
function valueDoc(typed2) {
  const annotations = [];
  for (const c of LAYER_ORDER) {
    const got = layer(typed2, LAYER_OF[c]).map(annotationOf).filter((r) => r !== null && r.value.case === c);
    annotations.push(...got.sort((a, b) => a.start - b.start || b.end - a.end));
  }
  const dated = layer(typed2, DATE_LAYER).find((a) => a.value.case === "documentDate");
  let date = null;
  if (dated && dated.value.case === "documentDate") {
    const d = dated.value.value;
    date = { start: dated.spans[0]?.start ?? 0, end: dated.spans[0]?.end ?? 0, year: d.year, month: d.month, day: d.day, iso: d.iso };
  }
  return { text: typed2.rawText, annotations, date };
}
function kindOfValue(v) {
  if (v.case === "temporal") return "date";
  if (v.case === "time") return v.kind === "date" || v.kind === "daterange" ? "date" : "time";
  return v.case;
}
function sorted(annotations) {
  return annotations.map((r, k) => ({ r, k })).sort((a, b) => a.r.start - b.r.start || b.r.end - a.r.end || a.k - b.k).map((x) => x.r);
}
function mentionsOf(doc2) {
  const out = [];
  for (const r of sorted(doc2.annotations)) {
    const last4 = out[out.length - 1];
    if (last4 && r.start < last4.end) {
      last4.end = Math.max(last4.end, r.end);
      last4.annotations.push(r);
    } else out.push({ n: out.length + 1, start: r.start, end: r.end, written: "", kind: "number", annotations: [r] });
  }
  for (const m of out) {
    m.written = written(doc2.text, m);
    m.kind = kindOf2(m.annotations);
  }
  return out;
}
function kindOf2(annotations) {
  const has2 = (k) => annotations.some((r) => r.value.case !== "number" && kindOfValue(r.value) === k);
  return ["money", "quantity", "date", "time"].find(has2) ?? "number";
}

// demo/web/src/viz/modelfinds.ts
var BUILT_IN_STEPS = ["turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-geo:names", "turbo-namefind:rule-entities"];
function stepsOf(kind) {
  const own4 = { pos: "turbo-tagger:pos", dependencies: "turbo-tagger:dependencies", lemmas: "turbo-tagger:lemmas" }[kind];
  return ["turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", own4];
}
var enc2 = new TextEncoder();
var dec2 = new TextDecoder();
function layer2(typed2, id) {
  const all = typed2.layers.filter((l) => l.id === id);
  return (all.find((l) => l.instance === "") ?? all[0])?.annotations;
}
function asked(typed2, id) {
  const found2 = layer2(typed2, id);
  if (!found2) throw new Error(`the answer has no ${id} layer`);
  return found2;
}
function placeOf(a, bytes4) {
  const [first, last4] = [a.spans[0], a.spans[a.spans.length - 1]];
  if (!first || !last4) throw new Error("an annotation has no span");
  if (!(first.start <= last4.end && last4.end <= bytes4.length)) throw new Error(`a span runs from ${first.start} to ${last4.end}, and the text has ${bytes4.length} bytes`);
  return { start: first.start, end: last4.end };
}
function sentencesOf(typed2) {
  const bytes4 = enc2.encode(typed2.rawText);
  return asked(typed2, "turbo:sentences").map((a) => placeOf(a, bytes4)).sort((a, b) => a.start - b.start).map((s2, i) => ({ n: i + 1, ...s2, text: dec2.decode(bytes4.subarray(s2.start, s2.end)) }));
}
function wordsOf(typed2, sentences) {
  const bytes4 = enc2.encode(typed2.rawText);
  return asked(typed2, "turbo:tokens").map((a, i) => {
    const s2 = placeOf(a, bytes4);
    const at = sentences.find((x) => x.start <= s2.start && s2.end <= x.end);
    return { n: i + 1, text: dec2.decode(bytes4.subarray(s2.start, s2.end)), sentence: at?.n ?? 0 };
  });
}
function grouped(plain4) {
  const [, sign, whole2, rest2] = /^([-+]?)(\d+)(.*)$/.exec(plain4) ?? [];
  if (whole2 === void 0) return plain4;
  return `${sign}${whole2.replace(/\B(?=(?:\d{3})+$)/g, ",")}${rest2}`;
}
var once = (parts) => [...new Set(parts)].join(" and ");
function amountOf(values) {
  return `(${once(values.flatMap((v) => v.case === "money" ? [`${grouped(v.plainAmount)} ${v.currency}`] : []))})`;
}
var DATE_KINDS = ["date", "daterange", "datetime", "datetimerange"];
function dayOf(values) {
  const iso = values.flatMap((v) => v.case === "temporal" ? [v.iso] : []);
  const timex = values.flatMap((v) => v.case === "time" && v.timex ? [v.timex] : []);
  const said3 = once(iso.length ? iso : timex);
  if (!said3) return "(no day of the calendar)";
  return said3.startsWith("(") ? said3 : `(${said3})`;
}
function valueMarks(typed2, kind, keep, read) {
  const doc2 = valueDoc(typed2);
  return mentionsOf({ ...doc2, annotations: doc2.annotations.filter(keep) }).map((m) => ({ kind, start: m.start, end: m.end, written: m.written, item: `${m.written} ${read(m.annotations.map((r) => r.value))}` }));
}
function foundIn(typed2) {
  const bytes4 = enc2.encode(typed2.rawText);
  const places = /* @__PURE__ */ new Map();
  for (const l of typed2.layers.filter((x) => x.id === "turbo:entities")) {
    for (const a of l.annotations) {
      if (a.value.case !== "entity" || a.value.value.tagset !== "turbo-geo:names" || a.value.value.kind !== "location") continue;
      const s2 = placeOf(a, bytes4);
      const written3 = dec2.decode(bytes4.subarray(s2.start, s2.end));
      places.set(`${s2.start}..${s2.end}`, { kind: "place", ...s2, written: written3, item: written3 });
    }
  }
  const dates = valueMarks(typed2, "date", (r) => r.value.case === "temporal" || r.value.case === "time" && DATE_KINDS.includes(r.value.kind), dayOf);
  const money = valueMarks(typed2, "money", (r) => r.value.case === "money", amountOf);
  const marks2 = [...places.values(), ...dates, ...money].sort((a, b) => a.start - b.start || b.end - a.end);
  return { text: typed2.rawText, sentences: sentencesOf(typed2), words: asked(typed2, "turbo:tokens").length, marks: marks2 };
}
var BUILT_IN = "Built into the server";
var CITIES = 7342;
var BUILT_IN_WHAT = `Named entity recognition (NER) with rules and a list of ${group(CITIES)} cities from Natural Earth, which is in the public domain. No model to download, nothing to agree to.`;
var SAMPLE_NAME = "The sample, with its sentences numbered and its places, dates and money marked. The arrow keys move from one mark to the next.";
var FOUND_NAME = "What the server finds with no model. The arrow keys move from one item to the next.";
var NONE = "none in this sample";
function rowsOf(found2) {
  const of = (kind) => found2.marks.flatMap((m, i) => m.kind === kind ? [{ text: m.item, mark: i }] : []);
  const n2 = found2.sentences.length;
  return [
    { kind: "sentence", label: "Sentences", items: n2 ? [{ text: group(n2), mark: null }] : [] },
    { kind: "place", label: "Places", items: of("place") },
    { kind: "date", label: "Dates", items: of("date") },
    { kind: "money", label: "Money", items: of("money") }
  ];
}
var NAMED = 5;
function rowSays(found2) {
  const names2 = [...new Set(found2.marks.filter((m) => m.kind === "place").map((m) => m.written))];
  const count4 = (kind) => found2.marks.filter((m) => m.kind === kind).length;
  const shown3 = names2.length > NAMED ? [...names2.slice(0, NAMED), `${names2.length - NAMED} more`] : names2;
  return [
    `The rules find ${counted2(found2.sentences.length, "sentence")}.`,
    names2.length ? `The list of cities has ${listed2(shown3)}.` : "The list of cities has no place in this sample.",
    `The rules read ${count4("date") ? counted2(count4("date"), "date") : "no date"}.`,
    `The rules read ${count4("money") ? counted2(count4("money"), "amount of money", "amounts of money") : "no amount of money"}.`
  ];
}
function markReads(found2, mark) {
  if (mark === null) return found2.sentences.length === 1 ? "One sentence." : `${group(found2.sentences.length)} sentences, each with its number before it.`;
  const m = found2.marks[mark];
  return `${m.item}: ${{ place: "a place", date: "a date", money: "an amount of money" }[m.kind]}.`;
}
function piecesOf(found2) {
  const bytes4 = enc2.encode(found2.text);
  const cuts = /* @__PURE__ */ new Set([0, bytes4.length]);
  for (const s2 of found2.sentences) cuts.add(s2.start).add(s2.end);
  for (const m of found2.marks) cuts.add(m.start).add(m.end);
  const at = [...cuts].sort((a, b) => a - b);
  return at.slice(0, -1).map((start3, i) => {
    const end = at[i + 1];
    const over = found2.marks.flatMap((m, k) => m.start <= start3 && end <= m.end ? [k] : []);
    return {
      text: dec2.decode(bytes4.subarray(start3, end)),
      sentence: found2.sentences.find((s2) => s2.start === start3)?.n ?? null,
      marks: over,
      starts: over.filter((k) => found2.marks[k].start === start3)
    };
  });
}
var EVERY_WORD = "Every word";
var CLOSEST2 = "closest";
var SCORE_HEAD = ["Sentence", "Cosine similarity"];
var PAIRS_NAME = "The first sentence, each word with its tag";
var TREE_NAME = "The first sentence as a tree";
var TAG_HEAD = ["Tag", "Meaning"];
var LABEL_HEAD = ["Label", "Meaning"];
var LEMMA_HEAD = ["Word", "Lemma"];
var NO_QUESTION = "Type a question into the box above and click Run.";
var NO_WORD = "The server finds no word in this sample, so there is nothing for the model to read.";
var NOT_A_TREE = "The model's answer for this sentence is not a tree.";
function notTried(kind, question, found2) {
  if (!found2.words) return NO_WORD;
  return kind === "embeddings" && !question ? NO_QUESTION : "";
}
var FIRST_WORDS = 48;
function firstWords(sentence4, most = FIRST_WORDS) {
  const all = [...sentence4];
  if (all.length <= most) return sentence4;
  const head2 = all.slice(0, most).join("");
  const space3 = head2.lastIndexOf(" ");
  return `${(space3 > most / 2 ? head2.slice(0, space3) : head2).replace(/[\s.,;:!?]+$/, "")}\u2026`;
}
function three(c) {
  const s2 = c.toFixed(3);
  return s2 === "-0.000" ? "0.000" : s2;
}
function scored(question, sentences, answer3) {
  const [q2, ...rest2] = vectorsOf(answer3, sentences.length + 1);
  const cosines = rest2.map((v) => cosine(q2, v));
  const best2 = three(Math.max(...cosines));
  const rows4 = sentences.map((s2, i) => ({ n: s2.n, words: firstWords(s2.text), cosine: three(cosines[i]), share: Math.min(1, Math.max(0, cosines[i])), closest: three(cosines[i]) === best2 }));
  const won = rows4.filter((r) => r.closest).map((r) => String(r.n));
  const line2 = q2.every((x) => x === 0) ? "The model found no word that it knows in the question, so every score is 0." : `"${question}" is closest to ${won.length === 1 ? "sentence" : "sentences"} ${listed2(won)}.`;
  return { kind: "embeddings", line: line2, says: line2, rows: q2.every((x) => x === 0) ? rows4.map((r) => ({ ...r, closest: false })) : rows4 };
}
function widthOf(answer3) {
  return Number(answer3.outputs[0]?.shape[1] ?? 0n);
}
function grouping(words2, sentences, cells) {
  const groups3 = sentences.map((s2) => ({ title: `Sentence ${s2.n}`, rows: words2.filter((w) => w.sentence === s2.n).map((w) => [String(w.n), w.text, ...cells(w)]) }));
  const outside = words2.filter((w) => w.sentence === 0).map((w) => [String(w.n), w.text, ...cells(w)]);
  return outside.length ? [...groups3, { title: "In no sentence", rows: outside }] : groups3;
}
function keyOf3(terms, meanings) {
  return [...new Set(terms)].filter(Boolean).map((term) => ({ term, meaning: Object.hasOwn(meanings, term) ? meanings[term] : "" }));
}
function readWords(typed2, id, read) {
  const sentences = sentencesOf(typed2);
  const words2 = wordsOf(typed2, sentences);
  const said3 = /* @__PURE__ */ new Map();
  for (const a of asked(typed2, id)) {
    const one2 = read(a);
    if (one2 && one2[0] < words2.length) said3.set(...one2);
  }
  return { sentences, words: words2, said: said3 };
}
function taggedWords(typed2) {
  const { sentences, words: words2, said: said3 } = readWords(typed2, "turbo:pos", (a) => a.value.case === "posTag" ? [a.value.value.targetIndex, a.value.value.tag] : null);
  const tag = (w) => said3.get(w.n - 1) ?? "";
  const pairs2 = words2.filter((w) => w.sentence === 1).map((w) => ({ word: w.text, tag: tag(w) }));
  return {
    kind: "pos",
    line: "The first sentence, with the model's tag under each word.",
    says: `The model has a tag for ${said3.size === words2.length ? "each of the" : `${group(said3.size)} of the`} ${counted2(words2.length, "word")}.`,
    pairs: pairs2,
    key: keyOf3(pairs2.map((p) => p.tag), PENN),
    every: { head: ["#", "Word", "Tag"], groups: grouping(words2, sentences, (w) => [tag(w)]) }
  };
}
function treeOf(words2, arcs) {
  const under = /* @__PURE__ */ new Map();
  for (const w of words2) {
    const arc = arcs.get(w.n - 1);
    if (arc) under.set(arc.head, [...under.get(arc.head) ?? [], w]);
  }
  const root = under.get(null)?.[0];
  if (!root) return null;
  const lines2 = [];
  const walk2 = (w, branch, rest2) => {
    lines2.push({ branch, word: w.text, label: arcs.get(w.n - 1)?.relation ?? "" });
    const next = under.get(w.n - 1) ?? [];
    next.forEach((d, i) => {
      const last4 = i === next.length - 1;
      walk2(d, `${rest2}${last4 ? "\u2514\u2500 " : "\u251C\u2500 "}`, `${rest2}${last4 ? "   " : "\u2502  "}`);
    });
  };
  walk2(root, "", "");
  return lines2.length === words2.length ? lines2 : null;
}
function treeText(lines2) {
  const long = (l) => [...l.branch, ...l.word].length;
  const column = Math.max(...lines2.map(long)) + 2;
  return lines2.map((l) => `${l.branch}${l.word}${" ".repeat(column - long(l))}${l.label}`.trimEnd());
}
function parsedWords(typed2) {
  const { sentences, words: words2, said: said3 } = readWords(typed2, "turbo:dependencies", (a) => a.value.case === "dependency" ? [a.value.value.targetIndex, { head: a.value.value.headIndex ?? null, relation: a.value.value.relation }] : null);
  const tree3 = treeOf(words2.filter((w) => w.sentence === 1), said3);
  const on = (w) => {
    const arc = said3.get(w.n - 1);
    if (!arc) return "";
    if (arc.head === null) return "none";
    const head2 = words2[arc.head];
    return head2 ? `${head2.text} (${head2.n})` : "";
  };
  return {
    kind: "dependencies",
    line: tree3 ? "The first sentence as a tree: each word under the word it depends on." : NOT_A_TREE,
    says: tree3 ? `The first sentence hangs on the word "${tree3[0].word}".` : NOT_A_TREE,
    tree: tree3,
    key: keyOf3((tree3 ?? []).map((l) => l.label), RELATIONS),
    every: { head: ["#", "Word", "Depends on", "Label"], groups: grouping(words2, sentences, (w) => [on(w), said3.get(w.n - 1)?.relation ?? ""]) }
  };
}
function lemmaWords(typed2) {
  const { sentences, words: words2, said: said3 } = readWords(typed2, "turbo:lemmas", (a) => a.value.case === "lemma" ? [a.value.value.targetIndex, a.value.value.lemma] : null);
  const lemma = (w) => said3.get(w.n - 1) ?? "";
  const rows4 = words2.filter((w) => lemma(w) && lemma(w).toLowerCase() !== w.text.toLowerCase()).map((w) => ({ word: w.text, lemma: lemma(w) }));
  const [n2, m] = [group(rows4.length), counted2(words2.length, "word")];
  const line2 = !rows4.length ? `None of the ${m} differs from its dictionary form.` : `${n2} of ${m} ${rows4.length === 1 ? "is not in its" : "are not in their"} dictionary form.`;
  return { kind: "lemmas", line: line2, says: line2, rows: rows4, every: { head: ["#", "Word", "Lemma"], groups: grouping(words2, sentences, (w) => [lemma(w)]) } };
}

// demo/web/src/viz/modelstory.ts
init_turbo_training_pb();
init_turbo_analysis_pb();
init_dom();

// demo/web/src/viz/modelterms.ts
function classOf(licenceClass) {
  if (licenceClass === "CLASS_PERMISSIVE") return "open";
  if (licenceClass === "CLASS_SHARE_ALIKE") return "alike";
  if (licenceClass === "CLASS_LOCAL_ONLY") return "local";
  return "other";
}
function licenceName(id) {
  const cc = /^CC-(BY(?:-[A-Z]{2})*)-(\d+\.\d+)(?:-(.+))?$/.exec(id);
  if (!cc) return id;
  return `CC ${cc[1]} ${cc[2]}${cc[3] ? ` ${cc[3]}` : ""}`;
}
function namesOf(terms) {
  return [...new Set(terms.map((t) => licenceName(t.licence)))];
}
function sameTerms(a, b) {
  return a.licence === b.licence && a.text === b.text;
}
var PLAIN = {
  open: "Use it for anything, at work too. If you pass it on, keep its licence with it and say where it came from.",
  alike: "Use it for anything, at work too. If you pass on the model, or something you built from it, that goes out under the same licence, names its source and says what you changed.",
  local: "Not for commercial use. Many of these terms allow research only: read them at the address below.",
  other: "Read the terms at the address below before you use it."
};
var KNOW = "What to know";
var OUR_READING = "This is our reading. The licence's own text is what counts.";
function knowLines(entry) {
  return [PLAIN[classOf(entry.licenceClass)], OUR_READING];
}
var COLUMNS = [", UPOS", ", XPOS", ", FEATS", ", lemma", ", deps"];
function sourcesOf(entry) {
  const seen2 = /* @__PURE__ */ new Map();
  for (const s2 of entry.trainedOn) {
    const column = COLUMNS.find((c) => s2.name.endsWith(c));
    const name = column ? s2.name.slice(0, -column.length) : s2.name;
    const key4 = `${name}
${s2.licence}`;
    if (!seen2.has(key4)) seen2.set(key4, { name, licence: s2.licence, terms: s2.licenceTerms });
  }
  return [...seen2.values()];
}
function becauseLine(entry, licence) {
  const under = sourcesOf(entry).filter((s2) => s2.licence === licence);
  if (!under.length) return `The model itself is under ${licenceName(licence)}.`;
  return `It learned from ${listed2(under.map((s2) => s2.name))}, which ${under.length === 1 ? "is" : "are"} under ${licenceName(licence)}.`;
}
function becauseLines(entry, asked3) {
  return [...new Set(asked3.map((t) => t.licence))].map((l) => becauseLine(entry, l));
}
function creditOf(attribution) {
  const parts = [...new Set(attribution.split(" | "))];
  if (parts.length === 1) return parts[0];
  let same = 0;
  while (parts.every((p) => same < p.length && p[same] === parts[0][same])) same++;
  const end = parts[0].lastIndexOf(". ", same - 1);
  if (end < 0) return parts.join(" | ");
  return `${parts[0].slice(0, end + 2)}${parts.map((p) => p.slice(end + 2)).join("; ")}`;
}
function secure(address3) {
  try {
    return new URL(address3).protocol === "https:";
  } catch {
    return false;
  }
}
var legalLabel = (licence) => `The text of ${licenceName(licence)}`;
var SAME_TEXT = "The same text at its publisher: ";
var NO_TEXT = "This page has no copy of it. Before you agree, read it at ";
function recordsLine(user2, licences, button) {
  if (!user2) return "This server does not know who you are, so it cannot record an agreement.";
  return `Clicking "${button}" records on this server that ${user2} agreed to ${listed2(licences)}, with the time and the name of this model.`;
}
var OWN_LICENCE = (licence) => `Its own licence: ${licenceName(licence)}`;
var LEARNED_FROM = (s2) => `Learned from ${s2.name}, under ${licenceName(s2.licence)}`;
var AGREED_TO = (licence) => `The terms you agreed to: ${licenceName(licence)}`;
var CREDIT = "Credit line to copy";
var COPY = "Copy";
var COPIED = "Copied.";
var NOT_COPIED = "The browser did not allow the copy.";
var FILES = "Files";
function isRule(line2) {
  const t = line2.trim();
  return t.length >= 3 && (/^=+$/.test(t) || /^-+$/.test(t));
}
var ITEM = /^((?:[a-z]{1,4}|\d{1,2})\.)\s+/;
var indentOf = (line2) => line2.length - line2.trimStart().length;
function legalBlocks(text) {
  const out = [];
  let lines2 = [];
  const end = () => {
    if (!lines2.length) return;
    const item = ITEM.exec(lines2[0].trimStart());
    out.push({ kind: "para", text: lines2.map((l) => l.trim()).join(" "), indent: indentOf(lines2[0]), hang: item ? item[1].length + 1 : 0 });
    lines2 = [];
  };
  for (const line2 of text.split("\n")) {
    if (!line2.trim()) end();
    else if (isRule(line2)) {
      end();
      out.push({ kind: "rule" });
    } else {
      if (ITEM.test(line2.trimStart())) end();
      lines2.push(line2);
    }
  }
  end();
  return out;
}

// demo/web/src/viz/modelstory.ts
var TITLES = { embeddings: "Embeddings", pos: "Part of speech", dependencies: "Dependencies", lemmas: "Lemmas" };
var KIND_LIST = "embeddings, pos, dependencies or lemmas";
function readModel(value, line2) {
  const [head2, kind, ...rest2] = value.trim().split(/\s+/);
  const eq = head2.indexOf("=");
  const id = eq < 0 ? head2 : head2.slice(0, eq);
  const name = eq < 0 ? id : head2.slice(eq + 1) || id;
  if (!id) throw new Error(`Model line ${line2} has no catalog id. A model line is an id, a kind and a sentence.`);
  if (!kind) throw new Error(`Model line ${line2}, ${id}, has no kind. Write ${KIND_LIST} after the id.`);
  if (!Object.hasOwn(TITLES, kind)) throw new Error(`Model line ${line2}, ${id}, has the kind ${kind}, which this block does not know. A kind is ${KIND_LIST}.`);
  const sentence4 = rest2.join(" ");
  if (!sentence4) throw new Error(`Model line ${line2}, ${id}, has no sentence after its kind that says what the model does.`);
  return { id, name, kind, sentence: sentence4 };
}
function readModels(values) {
  if (!values.length) throw new Error("This block has no model line. It needs one for each card.");
  const models5 = [];
  values.forEach((v, i) => {
    const model3 = readModel(v, i + 1);
    const before = models5.findIndex((m) => m.id === model3.id);
    if (before >= 0) throw new Error(`Model line ${i + 1} names ${model3.id} again. Model line ${before + 1} has it already: name each model once.`);
    models5.push(model3);
  });
  return models5;
}
function sampleOf(lines2) {
  const said3 = lines2.map((l) => l.trim()).filter(Boolean);
  if (!said3.length) throw new Error("There is no sample. Write a sentence or more in the first box.");
  return said3.join(" ");
}
function agreementsOf(r) {
  return (r?.accepted ?? []).flatMap((a) => a.terms ? [{ terms: a.terms, at: a.acceptedAt }] : []);
}
function without(agreed, terms) {
  return agreed.filter((a) => !terms.some((t) => sameTerms(a.terms, t)));
}
function recorded(agreed, terms, at) {
  return [...without(agreed, [terms]), { terms, at }];
}
function missingOf(entry, agreed) {
  return (entry?.terms ?? []).filter((t) => !agreed.some((a) => sameTerms(a.terms, t)));
}
function timeOf(seconds, zone) {
  const parts = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: zone }).formatToParts(new Date(Number(seconds) * 1e3));
  const of = (type) => parts.find((p) => p.type === type)?.value ?? "";
  return `${of("day")} ${of("month")} ${of("year")} at ${of("hour")}:${of("minute")}`;
}
var STATE_WORDS = {
  absent: "Not installed",
  waiting: "Waiting",
  installing: "Installing",
  installed: "Installed",
  loading: "Loading",
  trying: "Trying it on the sample",
  loaded: "Loaded",
  failed: "Failed"
};
var READY = "Ready";
function stateGlyph(state) {
  return state === "loaded" || state === "ready" ? "\u2713" : state === "failed" ? "\u2715" : "";
}
function stateOf(card2, served2) {
  if (card2.doing.kind !== "idle") return card2.doing.kind;
  if (served2.includes(card2.model.name)) return "loaded";
  return card2.installed ? "installed" : "absent";
}
function atWork(card2) {
  return ["waiting", "installing", "loading", "trying"].includes(card2.doing.kind);
}
function runOff(cards, queued) {
  return queued > 0 || cards.some(atWork) ? "Run and the two boxes are off while a card is at work." : "";
}
function canLoad(entry) {
  return entry.files.some((f) => f.path === "manifest.json");
}
function nextOf(card2, served2) {
  const e = card2.entry;
  if (!e || served2.includes(card2.model.name)) return null;
  if (card2.installed && !canLoad(e)) return null;
  if (card2.missing.length) return "terms";
  return card2.installed ? "load" : "install";
}
function mayWork(card2, a) {
  const e = card2.entry;
  if (!e || !a.live || !a.user || !a.admin) return false;
  if (card2.missing.length && a.off.includes("RecordLicenceAcceptance")) return false;
  if (!card2.installed && a.off.includes("InstallModel")) return false;
  return !canLoad(e) || !a.off.includes("LoadBundle");
}
var LABELS = { terms: "Read the terms", install: "Install", load: "Load" };
function buttonOf(card2, served2, a) {
  if (atWork(card2)) return null;
  const does = nextOf(card2, served2);
  if (!does) return null;
  return { label: card2.doing.kind === "failed" ? "Try again" : LABELS[does], does, enabled: does === "terms" || mayWork(card2, a) };
}
var agreeLabel = (card2) => card2.installed ? "I agree: load" : "I agree: install";
var NOT_NOW = "Not now";
var TRY_AGAIN = "Try it again";
function asksOf(card2, agreed, zone) {
  const terms = card2.entry?.terms ?? [];
  if (!terms.length) return "nothing to agree to";
  if (card2.missing.length) return `asks you to agree to ${listed2(namesOf(card2.missing))}`;
  const said3 = agreed.filter((a) => terms.some((t) => sameTerms(a.terms, t))).map((a) => `${licenceName(a.terms.licence)} on ${timeOf(a.at, zone)}`);
  return `you agreed to ${listed2(said3)}`;
}
function factsOf(card2, agreed, zone) {
  const e = card2.entry;
  if (!e) return [card2.model.id, "not in the catalog"];
  return [card2.model.id, `${size(e.totalBytes)} in ${counted2(e.files.length, "file")}`, `its own licence: ${licenceName(e.licence)}`, asksOf(card2, agreed, zone)];
}
var FACT_DOT = " \xB7 ";
function fileFact(bytes4) {
  const exact = counted2(Number(bytes4), "byte");
  return bytes4 < 1024n ? exact : `${size(bytes4)} (${exact})`;
}
var FROM = "Where it comes from";
var NO_ENTRY = (id) => `The catalog has no entry named ${id}.`;
var CANNOT_LOAD = "The files are on the server. An entry of this kind is not loaded as a model.";
function deviceOf(execution) {
  if (!execution) return null;
  return { cpu: execution.kind === 1 /* CPU */, name: execution.deviceName };
}
function loadedLine(name, device) {
  if (!device) return `Loaded as ${name}.`;
  if (device.cpu) return device.name ? `Loaded as ${name} on the CPU (${device.name}).` : `Loaded as ${name} on the CPU.`;
  return device.name ? `Loaded as ${name} on ${device.name}.` : `Loaded as ${name}.`;
}
function lineOf(card2, served2) {
  if (card2.doing.kind !== "idle") return "";
  if (served2.includes(card2.model.name)) return loadedLine(card2.model.name, card2.device);
  if (!card2.entry) return NO_ENTRY(card2.model.id);
  return card2.installed && !canLoad(card2.entry) ? CANNOT_LOAD : "";
}
function soFar(ms) {
  const s2 = Math.max(0, Math.floor(ms / 1e3));
  return s2 < 60 ? `${s2} s` : `${Math.floor(s2 / 60)} min ${String(s2 % 60).padStart(2, "0")} s`;
}
var loadingLine = (ms) => `The server is loading the model: ${soFar(ms)} so far.`;
function tryingLine(ms, first) {
  return `The model is running on the sample: ${soFar(ms)} so far.${first ? " The first call to a model that was just loaded is slow." : ""}`;
}
var BAR_GLYPH = { empty: "\u25CB", asked: "\u2193", arrived: "\u25CF", checked: "\u2713", failed: "\u2715" };
var BAR_WORDS = { empty: "not asked for yet", asked: "on its way", arrived: "arrived", checked: "checked", failed: "failed" };
function foldBars(bars, stage, fileIndex) {
  const next = [...bars];
  if (stage === 4 /* VERIFIED */) return next.map(() => "checked");
  if (fileIndex < 0 || fileIndex >= next.length) return next;
  if (stage === 2 /* DOWNLOADING */) next[fileIndex] = "asked";
  if (stage === 3 /* DOWNLOADED */) next[fileIndex] = "arrived";
  return next;
}
function failBars(bars) {
  const at = bars.includes("asked") ? bars.lastIndexOf("asked") : bars.lastIndexOf("arrived");
  if (at < 0) return bars.every((b) => b === "checked") ? [...bars] : [];
  return bars.map((b, i) => i === at ? "failed" : b);
}
function filesLine(bars, of, ms) {
  const k = of.length;
  const named6 = (i) => `File ${i + 1} of ${k}, ${of[i].path}`;
  const asked3 = bars.lastIndexOf("asked");
  if (asked3 >= 0) return `${named6(asked3)}, ${size(of[asked3].size)}: requested ${soFar(ms)} ago. The server reports a file when all of it has arrived.`;
  const arrived = bars.lastIndexOf("arrived");
  if (arrived >= 0) return `${named6(arrived)}, has arrived. The server is checking it: ${soFar(ms)} so far.`;
  if (bars.every((b) => b === "checked")) return k === 1 ? "The file is checked." : `All ${counted2(k, "file")} are checked.`;
  return `Asked the server to install the model ${soFar(ms)} ago.`;
}
function pathParts(path3) {
  return path3.match(/[^/]*\/+|[^/]+$/g) ?? [path3];
}
function wholeParts(text) {
  return text.split(/(CC BY[A-Z-]* \d\.\d(?: US)?|\d[\d.,]* (?:s|[KMG]iB)\b)/);
}
var SERVING = "Serving now:";
function servingLine(names2) {
  return names2.length ? `${SERVING} ${names2.join(", ")}.` : `${SERVING} nothing yet.`;
}
function onward(sentence4) {
  return /^(?:The|This|There|It|A) /.test(sentence4) ? sentence4[0].toLowerCase() + sentence4.slice(1) : sentence4;
}
var says = {
  asking: (title, id) => `${title}: asking the server to install ${id}.`,
  /** `bytes` is what is still to fetch: less than the whole when an earlier install left files that are checked. */
  admitted: (title, bytes4, entry) => {
    if (bytes4 === 0n) return `${title}: nothing to fetch, the files are already there.`;
    if (bytes4 < entry.totalBytes) return `${title}: the server will fetch the ${size(bytes4)} that are not there yet.`;
    return `${title}: the server will fetch ${size(bytes4)} in ${counted2(entry.files.length, "file")}.`;
  },
  asked: (title, f, k, path3) => `${title}: file ${f} of ${k}, ${path3}, is on its way.`,
  arrived: (title, f, k, path3) => `${title}: file ${f} of ${k}, ${path3}, has arrived.`,
  verified: (title, k, bytes4) => k === 1 ? `${title}: the file is checked, ${size(bytes4)}.` : `${title}: all ${counted2(k, "file")} are checked, ${size(bytes4)} in all.`,
  loading: (title, name) => `${title}: the server is loading the model as ${name}.`,
  trying: (title) => `${title}: the model is running on the sample.`,
  waiting: (title) => `${title}: this card waits its turn. The page works on one card at a time.`,
  opened: (title) => `${title}: the terms are open. Nothing is sent until you agree.`,
  closed: (title) => `${title}: the terms are closed again, and nothing was recorded.`,
  agreeing: (title, user2, licence) => `${title}: asking the server to record that ${user2} agrees to ${licenceName(licence)}.`,
  /** What a card came to in the end, in the words the card has: a result, a failure, files that are not loaded. */
  ended: (title, sentence4) => `${title}: ${onward(sentence4)}`
};
var NO_CATALOG = 'This server has no model catalog, so there is nothing to install from this page. Start it as "Start a server with a catalog" below shows, then click Run again.';
var WHERE_TO_GO = 'The section "Start a server with a catalog" below has the command.';
var NO_ZOO = `This server lists its catalog and will not install from it: it was started without --zoo. The cards show what there is. ${WHERE_TO_GO}`;
var NO_USER = `This server was started without --workbench-user, so it cannot record who agrees or installs. ${WHERE_TO_GO}`;
function offNotice(off2) {
  return `This page may not send ${listed2([...off2])}: the server was started without --workbench-allow for ${off2.length === 1 ? "it" : "them"}. ${WHERE_TO_GO}`;
}
function noticesOf(acc, off2) {
  if (!acc) return off2.length ? [offNotice(off2)] : [];
  if (!acc.admin) return [NO_ZOO];
  const out = [];
  if (!acc.user) out.push(NO_USER);
  if (off2.length) out.push(offNotice(off2));
  return out;
}
var WRITES = ["RecordLicenceAcceptance", "InstallModel", "LoadBundle"];
function offCalls(forwarded, paths) {
  if (!forwarded) return [];
  return WRITES.filter((m) => paths[m] && !forwarded.includes(paths[m]));
}
var answers = {
  catalog: (n2) => counted2(n2, "entry", "entries"),
  agreements: (r) => {
    if (!r.user) return "no user named";
    const licences = [...new Set(agreementsOf(r).map((a) => licenceName(a.terms.licence)))];
    return licences.length ? `${r.user} has agreed to ${listed2(licences)}` : `${r.user} has agreed to nothing yet`;
  },
  capabilities: (n2) => n2 === 0 ? "serving no model" : `serving ${counted2(n2, "model")}`,
  sample: (found2) => {
    const n2 = (kind) => found2.marks.filter((m) => m.kind === kind).length;
    return [counted2(found2.sentences.length, "sentence"), counted2(n2("place"), "place"), counted2(n2("date"), "date"), counted2(n2("money"), "amount of money", "amounts of money")].join(", ");
  },
  recorded: (user2) => `recorded for ${user2}`,
  installed: (messages, bytes4) => `${counted2(messages, "message")}, ${counted2(Number(bytes4), "byte")} verified`,
  folder: (there) => there ? "found its folder" : "has no folder for it",
  loaded: (name, device) => {
    if (device?.cpu) return `serves as ${name} on the CPU`;
    return device?.name ? `serves as ${name} on ${device.name}` : `serves as ${name}`;
  },
  vectors: (n2, width) => `${n2} vectors of ${width} numbers`,
  words: (n2, kind) => {
    const with_ = { pos: "a tag", dependencies: "the word it depends on", lemmas: "a lemma" }[kind];
    return `${counted2(n2, "word")}, each with ${with_}`;
  }
};
var RUNNING = "still running";
var STOPPED = "stopped before the answer came";
var FOR_RUN = "Run";
var FAILED_CALL = "Failed: ";
var LOG_HEAD = ["#", "Call", "For", "Answer", "Took"];
var LOG_TITLE = "What the page sent";
var logSummary = (n2) => `${LOG_TITLE}: ${counted2(n2, "call")}`;
function took(ms) {
  if (ms === null) return "";
  const whole2 = Math.max(1, Math.round(ms));
  return whole2 < 1e3 ? `${whole2} ms` : `${(ms / 1e3).toFixed(1)} s`;
}
function deviceAsk(devices) {
  return devices.some((d) => d.kind !== 1 /* CPU */ && d.kind !== 0 /* UNSPECIFIED */) ? "select" : "cpu";
}
function retryOnCpu(message) {
  return message.includes("TURBO_E_DEVICE_NOT_FOUND");
}

// demo/web/src/learn/analysis.ts
init_esm2();
async function analyzed(request, ctx, seen2) {
  let done;
  for await (const event2 of ctx.clients.analysis.analyzeDocumentProgressive(request, { signal: ctx.signal })) {
    seen2?.(event2);
    if (event2.event.case === "complete") done = event2;
  }
  if (!done) throw new ConnectError("the stream ended without its final answer", Code.DataLoss);
  return done;
}
function finalOf(event2) {
  if (event2.event.case !== "complete") throw new Error("the answer is not the stream's final event");
  return event2.event.value;
}
function typedOf(event2) {
  const typed2 = finalOf(event2).typed;
  if (!typed2) throw new Error("the answer has no typed projection");
  return typed2;
}
function layerOf(typed2, id) {
  const all = typed2.layers.filter((l) => l.id === id);
  return all.find((l) => l.instance === "") ?? all[0];
}
function annotationsOf(typed2, id) {
  const layer3 = layerOf(typed2, id);
  if (!layer3) throw new Error(`the answer has no ${id} layer`);
  return layer3.annotations;
}
function spanOf(a) {
  if (!a.spans.length) throw new Error("an annotation has no span");
  return { start: a.spans[0].start, end: a.spans[a.spans.length - 1].end };
}

// demo/web/src/learn/modelcards.ts
init_esm();
init_esm2();
init_dom();
init_errors();
init_turbo_analysis_pb();
init_turbo_training_pb();
init_turbo_typed_annotations_pb();

// demo/web/src/viz/modelfaults.ts
init_esm2();
init_dom();
init_errors();
var SAID = "What the server said";
var CODE = {
  invalidArgument: 256,
  invalidState: 261,
  outOfMemory: 768,
  busy: 769,
  capacity: 771,
  deviceNotFound: 1024,
  deviceUnavailable: 1025,
  runtime: 1026,
  notFound: 1280,
  invalid: 1281,
  integrity: 1282,
  noArtifact: 1283
};
var turboCode = (e) => Number(e.metadata.get("turbo-code") ?? 0);
function away(e) {
  return e.cause instanceof TypeError || (e.code === Code.Unavailable || e.code === Code.Unknown) && !turboCode(e);
}
function statusWords(code) {
  return codeName(code).replaceAll("_", " ");
}
function statusName2(code) {
  return codeName(code).toUpperCase();
}
function saidOf(e) {
  return `${statusName2(e.code)}: ${e.rawMessage}`;
}
var sized2 = (bytes4) => size(bytes4).replace(".0 ", " ");
function atAddress(message) {
  return /^.*(?:: |; )address: (.*?)(?:; registry: .*)?$/.exec(message)?.[1] ?? message;
}
function fetchFault(message, file) {
  const what = file || "a file";
  const answered = /http status: (\d{3})/.exec(message);
  if (answered) return `The server could not download ${what}: its address answered ${answered[1]}.`;
  if (/timeout: (?!resolve|connect)/i.test(message)) return `The server could not download ${what}: its address stopped answering.`;
  if (/host not found|failed to lookup address|connection failed|connection refused|timeout: (?:resolve|connect)|network is unreachable|no route to host/i.test(message)) return `The server could not reach the address of ${what}. Check that this machine is online.`;
  return `The server could not download ${what}.`;
}
var CHECKS = {
  size: "its size is",
  "SHA-256": "its SHA-256 is",
  "SHA-512": "its SHA-512 is",
  "download size": "the size of its download is",
  "download SHA-256": "the SHA-256 of its download is",
  "unpacked file": "what its download unpacks to is"
};
var CHECKED = new RegExp(`([^:;]+): (${Object.keys(CHECKS).join("|")}) is .*, the index says `);
function checkFault(message, about) {
  const found2 = CHECKED.exec(message);
  if (!found2) return "The server checked the files, and they are not the ones the catalog lists.";
  const file = found2[1].trim().replace(`${about.id}/`, "");
  return `The server checked ${file} and did not keep it: ${CHECKS[found2[2]]} not what the catalog lists.`;
}
function roomFault(message) {
  const n2 = /needs (\d+) bytes and a margin of (\d+) bytes; .* has (\d+) free/.exec(message);
  if (!n2) return "The server's disk has no room for this model.";
  return `The server's disk has no room for this model: it needs ${sized2(BigInt(n2[1]))} with ${sized2(BigInt(n2[2]))} to spare, and ${sized2(BigInt(n2[3]))} are free.`;
}
var unagreed = (about, before) => {
  const licences = about.licences.length ? listed2(about.licences.map(licenceName)) : "this model's terms";
  return `The server has no agreement from ${about.user || "you"} to ${licences}, and it needs one before it ${before} the model.`;
};
function unmarked(message) {
  return message.replace(/^TURBO_E_[A-Z0-9_]+(?: field \d+)?: /, "");
}
var refused2 = (e) => `The server refused: ${statusWords(e.code)}.`;
function installSentence(e, about) {
  const message = unmarked(e.rawMessage);
  switch (turboCode(e)) {
    case CODE.busy:
      return "The server is busy with another install, and it takes one at a time. Try again when that one has ended.";
    case CODE.notFound:
      return `The server's catalog has no entry named ${about.id}.`;
    case CODE.invalidState:
      return wantsAgreement(e) ? unagreed(about, "fetches") : refused2(e);
    case CODE.capacity:
      return roomFault(message);
    case CODE.integrity:
      return checkFault(message, about);
    case CODE.runtime: {
      if (!message.startsWith("GET ")) return /no space left/i.test(message) ? "The server's disk is full." : refused2(e);
      const said3 = atAddress(message);
      return CHECKED.test(said3) ? checkFault(said3, about) : fetchFault(said3, about.file);
    }
    default:
      return refused2(e);
  }
}
var NOT_INSTALLED = "The model is not installed.";
var NOT_LOADED = "The model's files are installed, and the model is not loaded.";
var own2 = (e, after2) => ({ sentence: `${e instanceof Error ? e.message : String(e)} ${after2}`, said: "" });
function installFault(e, about) {
  const after2 = about.verified ? NOT_LOADED : NOT_INSTALLED;
  if (!(e instanceof ConnectError)) return own2(e, after2);
  if (away(e)) return { sentence: about.verified ? `The server stopped answering. ${after2}` : "The server stopped answering before it said that the model is installed. Look at its terminal, then click Run.", said: saidOf(e) };
  return { sentence: `${installSentence(e, about)} ${after2}`, said: saidOf(e) };
}
function alreadyServed(e) {
  return e instanceof ConnectError && /a model named .+ is already served/.test(e.rawMessage);
}
function wantsAgreement(e) {
  return e instanceof ConnectError && turboCode(e) === CODE.invalidState && /has not accepted/.test(e.rawMessage);
}
function loadSentence(e, about) {
  switch (turboCode(e)) {
    case CODE.invalidState:
      return wantsAgreement(e) ? unagreed(about, "loads") : refused2(e);
    case CODE.outOfMemory:
      return "The server has too little memory left for this model.";
    case CODE.deviceNotFound:
      return "The server has no device that can run this model.";
    case CODE.deviceUnavailable:
      return "The device for this model cannot be used now: it may be busy or gone.";
    case CODE.notFound:
    case CODE.invalid:
    case CODE.integrity:
    case CODE.noArtifact:
      return "The server could not read the model from its files.";
    default:
      if (e.code === Code.Unimplemented) return "This server does not load a model while it runs: it was started without --admin.";
      return refused2(e);
  }
}
function loadFault(e, about) {
  if (!(e instanceof ConnectError)) return { sentence: e instanceof Error ? e.message : String(e), said: "" };
  if (away(e)) return { sentence: "The server stopped answering before it said that the model is loaded. Look at its terminal, then click Run.", said: saidOf(e) };
  return { sentence: `${loadSentence(e, about)} ${NOT_LOADED}`, said: saidOf(e) };
}
var NO_DIR = "The server ended the install without saying where the model is.";
var noFolder = (id) => `The server lists no folder for ${id} any more. Click Run to read its catalog again.`;
function agreeFault(e, licence, installed) {
  const after2 = `Your agreement to ${licenceName(licence)} is not recorded. ${installed ? NOT_LOADED : NOT_INSTALLED}`;
  if (!(e instanceof ConnectError)) return own2(e, after2);
  return { sentence: `${away(e) ? "The server did not answer." : refused2(e)} ${after2}`, said: saidOf(e) };
}
function notServed(e) {
  return e instanceof ConnectError && turboCode(e) === CODE.notFound && /no model .+ is served here/.test(e.rawMessage);
}
function tryFault(e) {
  if (!(e instanceof ConnectError)) return { sentence: `The model is loaded, and this page could not read its answer to the sample: ${e instanceof Error ? e.message : String(e)}.`, said: "" };
  if (notServed(e)) return { sentence: "The server does not serve this model any more: it was unloaded, or the server was started again.", said: saidOf(e) };
  if (away(e)) return { sentence: "The server stopped answering while the model ran on the sample. Look at its terminal, then click Run.", said: saidOf(e) };
  return { sentence: `The model is loaded, and the call to try it on the sample failed (${statusName2(e.code)}).`, said: saidOf(e) };
}

// demo/web/src/learn/modellog.ts
init_dom();
init_errors();

// demo/web/src/learn/modelparts.ts
init_dom();

// demo/web/src/learn/licencetexts.ts
var TEXTS = {
  "CC-BY-SA-4.0": `Attribution-ShareAlike 4.0 International

=======================================================================

Creative Commons Corporation ("Creative Commons") is not a law firm and
does not provide legal services or legal advice. Distribution of
Creative Commons public licenses does not create a lawyer-client or
other relationship. Creative Commons makes its licenses and related
information available on an "as-is" basis. Creative Commons gives no
warranties regarding its licenses, any material licensed under their
terms and conditions, or any related information. Creative Commons
disclaims all liability for damages resulting from their use to the
fullest extent possible.

Using Creative Commons Public Licenses

Creative Commons public licenses provide a standard set of terms and
conditions that creators and other rights holders may use to share
original works of authorship and other material subject to copyright
and certain other rights specified in the public license below. The
following considerations are for informational purposes only, are not
exhaustive, and do not form part of our licenses.

     Considerations for licensors: Our public licenses are
     intended for use by those authorized to give the public
     permission to use material in ways otherwise restricted by
     copyright and certain other rights. Our licenses are
     irrevocable. Licensors should read and understand the terms
     and conditions of the license they choose before applying it.
     Licensors should also secure all rights necessary before
     applying our licenses so that the public can reuse the
     material as expected. Licensors should clearly mark any
     material not subject to the license. This includes other CC-
     licensed material, or material used under an exception or
     limitation to copyright. More considerations for licensors:
     wiki.creativecommons.org/Considerations_for_licensors

     Considerations for the public: By using one of our public
     licenses, a licensor grants the public permission to use the
     licensed material under specified terms and conditions. If
     the licensor's permission is not necessary for any reason--for
     example, because of any applicable exception or limitation to
     copyright--then that use is not regulated by the license. Our
     licenses grant only permissions under copyright and certain
     other rights that a licensor has authority to grant. Use of
     the licensed material may still be restricted for other
     reasons, including because others have copyright or other
     rights in the material. A licensor may make special requests,
     such as asking that all changes be marked or described.
     Although not required by our licenses, you are encouraged to
     respect those requests where reasonable. More_considerations
     for the public:
     wiki.creativecommons.org/Considerations_for_licensees

=======================================================================

Creative Commons Attribution-ShareAlike 4.0 International Public
License

By exercising the Licensed Rights (defined below), You accept and agree
to be bound by the terms and conditions of this Creative Commons
Attribution-ShareAlike 4.0 International Public License ("Public
License"). To the extent this Public License may be interpreted as a
contract, You are granted the Licensed Rights in consideration of Your
acceptance of these terms and conditions, and the Licensor grants You
such rights in consideration of benefits the Licensor receives from
making the Licensed Material available under these terms and
conditions.


Section 1 -- Definitions.

  a. Adapted Material means material subject to Copyright and Similar
     Rights that is derived from or based upon the Licensed Material
     and in which the Licensed Material is translated, altered,
     arranged, transformed, or otherwise modified in a manner requiring
     permission under the Copyright and Similar Rights held by the
     Licensor. For purposes of this Public License, where the Licensed
     Material is a musical work, performance, or sound recording,
     Adapted Material is always produced where the Licensed Material is
     synched in timed relation with a moving image.

  b. Adapter's License means the license You apply to Your Copyright
     and Similar Rights in Your contributions to Adapted Material in
     accordance with the terms and conditions of this Public License.

  c. BY-SA Compatible License means a license listed at
     creativecommons.org/compatiblelicenses, approved by Creative
     Commons as essentially the equivalent of this Public License.

  d. Copyright and Similar Rights means copyright and/or similar rights
     closely related to copyright including, without limitation,
     performance, broadcast, sound recording, and Sui Generis Database
     Rights, without regard to how the rights are labeled or
     categorized. For purposes of this Public License, the rights
     specified in Section 2(b)(1)-(2) are not Copyright and Similar
     Rights.

  e. Effective Technological Measures means those measures that, in the
     absence of proper authority, may not be circumvented under laws
     fulfilling obligations under Article 11 of the WIPO Copyright
     Treaty adopted on December 20, 1996, and/or similar international
     agreements.

  f. Exceptions and Limitations means fair use, fair dealing, and/or
     any other exception or limitation to Copyright and Similar Rights
     that applies to Your use of the Licensed Material.

  g. License Elements means the license attributes listed in the name
     of a Creative Commons Public License. The License Elements of this
     Public License are Attribution and ShareAlike.

  h. Licensed Material means the artistic or literary work, database,
     or other material to which the Licensor applied this Public
     License.

  i. Licensed Rights means the rights granted to You subject to the
     terms and conditions of this Public License, which are limited to
     all Copyright and Similar Rights that apply to Your use of the
     Licensed Material and that the Licensor has authority to license.

  j. Licensor means the individual(s) or entity(ies) granting rights
     under this Public License.

  k. Share means to provide material to the public by any means or
     process that requires permission under the Licensed Rights, such
     as reproduction, public display, public performance, distribution,
     dissemination, communication, or importation, and to make material
     available to the public including in ways that members of the
     public may access the material from a place and at a time
     individually chosen by them.

  l. Sui Generis Database Rights means rights other than copyright
     resulting from Directive 96/9/EC of the European Parliament and of
     the Council of 11 March 1996 on the legal protection of databases,
     as amended and/or succeeded, as well as other essentially
     equivalent rights anywhere in the world.

  m. You means the individual or entity exercising the Licensed Rights
     under this Public License. Your has a corresponding meaning.


Section 2 -- Scope.

  a. License grant.

       1. Subject to the terms and conditions of this Public License,
          the Licensor hereby grants You a worldwide, royalty-free,
          non-sublicensable, non-exclusive, irrevocable license to
          exercise the Licensed Rights in the Licensed Material to:

            a. reproduce and Share the Licensed Material, in whole or
               in part; and

            b. produce, reproduce, and Share Adapted Material.

       2. Exceptions and Limitations. For the avoidance of doubt, where
          Exceptions and Limitations apply to Your use, this Public
          License does not apply, and You do not need to comply with
          its terms and conditions.

       3. Term. The term of this Public License is specified in Section
          6(a).

       4. Media and formats; technical modifications allowed. The
          Licensor authorizes You to exercise the Licensed Rights in
          all media and formats whether now known or hereafter created,
          and to make technical modifications necessary to do so. The
          Licensor waives and/or agrees not to assert any right or
          authority to forbid You from making technical modifications
          necessary to exercise the Licensed Rights, including
          technical modifications necessary to circumvent Effective
          Technological Measures. For purposes of this Public License,
          simply making modifications authorized by this Section 2(a)
          (4) never produces Adapted Material.

       5. Downstream recipients.

            a. Offer from the Licensor -- Licensed Material. Every
               recipient of the Licensed Material automatically
               receives an offer from the Licensor to exercise the
               Licensed Rights under the terms and conditions of this
               Public License.

            b. Additional offer from the Licensor -- Adapted Material.
               Every recipient of Adapted Material from You
               automatically receives an offer from the Licensor to
               exercise the Licensed Rights in the Adapted Material
               under the conditions of the Adapter's License You apply.

            c. No downstream restrictions. You may not offer or impose
               any additional or different terms or conditions on, or
               apply any Effective Technological Measures to, the
               Licensed Material if doing so restricts exercise of the
               Licensed Rights by any recipient of the Licensed
               Material.

       6. No endorsement. Nothing in this Public License constitutes or
          may be construed as permission to assert or imply that You
          are, or that Your use of the Licensed Material is, connected
          with, or sponsored, endorsed, or granted official status by,
          the Licensor or others designated to receive attribution as
          provided in Section 3(a)(1)(A)(i).

  b. Other rights.

       1. Moral rights, such as the right of integrity, are not
          licensed under this Public License, nor are publicity,
          privacy, and/or other similar personality rights; however, to
          the extent possible, the Licensor waives and/or agrees not to
          assert any such rights held by the Licensor to the limited
          extent necessary to allow You to exercise the Licensed
          Rights, but not otherwise.

       2. Patent and trademark rights are not licensed under this
          Public License.

       3. To the extent possible, the Licensor waives any right to
          collect royalties from You for the exercise of the Licensed
          Rights, whether directly or through a collecting society
          under any voluntary or waivable statutory or compulsory
          licensing scheme. In all other cases the Licensor expressly
          reserves any right to collect such royalties.


Section 3 -- License Conditions.

Your exercise of the Licensed Rights is expressly made subject to the
following conditions.

  a. Attribution.

       1. If You Share the Licensed Material (including in modified
          form), You must:

            a. retain the following if it is supplied by the Licensor
               with the Licensed Material:

                 i. identification of the creator(s) of the Licensed
                    Material and any others designated to receive
                    attribution, in any reasonable manner requested by
                    the Licensor (including by pseudonym if
                    designated);

                ii. a copyright notice;

               iii. a notice that refers to this Public License;

                iv. a notice that refers to the disclaimer of
                    warranties;

                 v. a URI or hyperlink to the Licensed Material to the
                    extent reasonably practicable;

            b. indicate if You modified the Licensed Material and
               retain an indication of any previous modifications; and

            c. indicate the Licensed Material is licensed under this
               Public License, and include the text of, or the URI or
               hyperlink to, this Public License.

       2. You may satisfy the conditions in Section 3(a)(1) in any
          reasonable manner based on the medium, means, and context in
          which You Share the Licensed Material. For example, it may be
          reasonable to satisfy the conditions by providing a URI or
          hyperlink to a resource that includes the required
          information.

       3. If requested by the Licensor, You must remove any of the
          information required by Section 3(a)(1)(A) to the extent
          reasonably practicable.

  b. ShareAlike.

     In addition to the conditions in Section 3(a), if You Share
     Adapted Material You produce, the following conditions also apply.

       1. The Adapter's License You apply must be a Creative Commons
          license with the same License Elements, this version or
          later, or a BY-SA Compatible License.

       2. You must include the text of, or the URI or hyperlink to, the
          Adapter's License You apply. You may satisfy this condition
          in any reasonable manner based on the medium, means, and
          context in which You Share Adapted Material.

       3. You may not offer or impose any additional or different terms
          or conditions on, or apply any Effective Technological
          Measures to, Adapted Material that restrict exercise of the
          rights granted under the Adapter's License You apply.


Section 4 -- Sui Generis Database Rights.

Where the Licensed Rights include Sui Generis Database Rights that
apply to Your use of the Licensed Material:

  a. for the avoidance of doubt, Section 2(a)(1) grants You the right
     to extract, reuse, reproduce, and Share all or a substantial
     portion of the contents of the database;

  b. if You include all or a substantial portion of the database
     contents in a database in which You have Sui Generis Database
     Rights, then the database in which You have Sui Generis Database
     Rights (but not its individual contents) is Adapted Material,

     including for purposes of Section 3(b); and
  c. You must comply with the conditions in Section 3(a) if You Share
     all or a substantial portion of the contents of the database.

For the avoidance of doubt, this Section 4 supplements and does not
replace Your obligations under this Public License where the Licensed
Rights include other Copyright and Similar Rights.


Section 5 -- Disclaimer of Warranties and Limitation of Liability.

  a. UNLESS OTHERWISE SEPARATELY UNDERTAKEN BY THE LICENSOR, TO THE
     EXTENT POSSIBLE, THE LICENSOR OFFERS THE LICENSED MATERIAL AS-IS
     AND AS-AVAILABLE, AND MAKES NO REPRESENTATIONS OR WARRANTIES OF
     ANY KIND CONCERNING THE LICENSED MATERIAL, WHETHER EXPRESS,
     IMPLIED, STATUTORY, OR OTHER. THIS INCLUDES, WITHOUT LIMITATION,
     WARRANTIES OF TITLE, MERCHANTABILITY, FITNESS FOR A PARTICULAR
     PURPOSE, NON-INFRINGEMENT, ABSENCE OF LATENT OR OTHER DEFECTS,
     ACCURACY, OR THE PRESENCE OR ABSENCE OF ERRORS, WHETHER OR NOT
     KNOWN OR DISCOVERABLE. WHERE DISCLAIMERS OF WARRANTIES ARE NOT
     ALLOWED IN FULL OR IN PART, THIS DISCLAIMER MAY NOT APPLY TO YOU.

  b. TO THE EXTENT POSSIBLE, IN NO EVENT WILL THE LICENSOR BE LIABLE
     TO YOU ON ANY LEGAL THEORY (INCLUDING, WITHOUT LIMITATION,
     NEGLIGENCE) OR OTHERWISE FOR ANY DIRECT, SPECIAL, INDIRECT,
     INCIDENTAL, CONSEQUENTIAL, PUNITIVE, EXEMPLARY, OR OTHER LOSSES,
     COSTS, EXPENSES, OR DAMAGES ARISING OUT OF THIS PUBLIC LICENSE OR
     USE OF THE LICENSED MATERIAL, EVEN IF THE LICENSOR HAS BEEN
     ADVISED OF THE POSSIBILITY OF SUCH LOSSES, COSTS, EXPENSES, OR
     DAMAGES. WHERE A LIMITATION OF LIABILITY IS NOT ALLOWED IN FULL OR
     IN PART, THIS LIMITATION MAY NOT APPLY TO YOU.

  c. The disclaimer of warranties and limitation of liability provided
     above shall be interpreted in a manner that, to the extent
     possible, most closely approximates an absolute disclaimer and
     waiver of all liability.


Section 6 -- Term and Termination.

  a. This Public License applies for the term of the Copyright and
     Similar Rights licensed here. However, if You fail to comply with
     this Public License, then Your rights under this Public License
     terminate automatically.

  b. Where Your right to use the Licensed Material has terminated under
     Section 6(a), it reinstates:

       1. automatically as of the date the violation is cured, provided
          it is cured within 30 days of Your discovery of the
          violation; or

       2. upon express reinstatement by the Licensor.

     For the avoidance of doubt, this Section 6(b) does not affect any
     right the Licensor may have to seek remedies for Your violations
     of this Public License.

  c. For the avoidance of doubt, the Licensor may also offer the
     Licensed Material under separate terms or conditions or stop
     distributing the Licensed Material at any time; however, doing so
     will not terminate this Public License.

  d. Sections 1, 5, 6, 7, and 8 survive termination of this Public
     License.


Section 7 -- Other Terms and Conditions.

  a. The Licensor shall not be bound by any additional or different
     terms or conditions communicated by You unless expressly agreed.

  b. Any arrangements, understandings, or agreements regarding the
     Licensed Material not stated herein are separate from and
     independent of the terms and conditions of this Public License.


Section 8 -- Interpretation.

  a. For the avoidance of doubt, this Public License does not, and
     shall not be interpreted to, reduce, limit, restrict, or impose
     conditions on any use of the Licensed Material that could lawfully
     be made without permission under this Public License.

  b. To the extent possible, if any provision of this Public License is
     deemed unenforceable, it shall be automatically reformed to the
     minimum extent necessary to make it enforceable. If the provision
     cannot be reformed, it shall be severed from this Public License
     without affecting the enforceability of the remaining terms and
     conditions.

  c. No term or condition of this Public License will be waived and no
     failure to comply consented to unless expressly agreed to by the
     Licensor.

  d. Nothing in this Public License constitutes or may be interpreted
     as a limitation upon, or waiver of, any privileges and immunities
     that apply to the Licensor or You, including from the legal
     processes of any jurisdiction or authority.


=======================================================================

Creative Commons is not a party to its public licenses.
Notwithstanding, Creative Commons may elect to apply one of its public
licenses to material it publishes and in those instances will be
considered the "Licensor." Except for the limited purpose of indicating
that material is shared under a Creative Commons public license or as
otherwise permitted by the Creative Commons policies published at
creativecommons.org/policies, Creative Commons does not authorize the
use of the trademark "Creative Commons" or any other trademark or logo
of Creative Commons without its prior written consent including,
without limitation, in connection with any unauthorized modifications
to any of its public licenses or any other arrangements,
understandings, or agreements concerning use of licensed material. For
the avoidance of doubt, this paragraph does not form part of the public
licenses.

Creative Commons may be contacted at creativecommons.org.
`
};

// demo/web/src/learn/modelparts.ts
var ids = 0;
function named(e) {
  e.id = `ms-${++ids}`;
  return e;
}
var hidden = (text) => el("span", { class: "ms-sr", text });
var glyph = (text) => el("span", { class: "ms-glyph", "aria-hidden": "true", text });
function breaking(path3) {
  return pathParts(path3).flatMap((part3, i) => i ? [el("wbr"), part3] : [part3]);
}
function address2(text) {
  if (!secure(text)) return el("code", { class: "ms-addr" }, breaking(text));
  return el("a", { class: "ms-addr", href: text, target: "_blank", rel: "noopener noreferrer" }, breaking(text));
}
function whole(text) {
  return wholeParts(text).map((part3, i) => i % 2 ? el("span", { class: "ms-whole", text: part3 }) : part3);
}
function chipParts(state) {
  const g = stateGlyph(state);
  return [...g ? [glyph(g)] : [], state === "ready" ? READY : STATE_WORDS[state]];
}
function factsParts(facts2) {
  return facts2.map((f, i) => el("span", { class: i ? "ms-fact" : "ms-fact ms-id" }, whole(f), i < facts2.length - 1 ? FACT_DOT : null));
}
function knowPart(entry) {
  return el("div", { class: "ms-know" }, el("h4", { text: KNOW }), el("ul", {}, knowLines(entry).map((line2) => el("li", { text: line2 }))));
}
function creditPart(text) {
  const head2 = el("div", { class: "ms-credit-head" }, el("h4", { text: CREDIT }));
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    const done = el("span", { class: "ms-copied", role: "status" });
    const button = el("button", { type: "button", class: "ms-copy", text: COPY });
    button.addEventListener("click", () => {
      navigator.clipboard.writeText(text).then(
        () => void (done.textContent = COPIED),
        () => void (done.textContent = NOT_COPIED)
      );
    });
    head2.append(done, button);
  }
  return el("div", { class: "ms-credit" }, head2, el("p", { class: "ms-credit-text" }, breaking(text)));
}
function fromParts(entry, asks) {
  const parts = [
    asks ? null : knowPart(entry),
    el(
      "ul",
      { class: "ms-learned" },
      el("li", {}, whole(OWN_LICENCE(entry.licence)), ", ", address2(entry.licenceTerms)),
      asks ? null : entry.terms.map((t) => el("li", {}, whole(AGREED_TO(t.licence)), ", ", address2(t.text))),
      sourcesOf(entry).map((s2) => el("li", {}, whole(LEARNED_FROM(s2)), s2.terms ? [", ", address2(s2.terms)] : null))
    ),
    entry.attribution ? creditPart(creditOf(entry.attribution)) : null,
    el("div", { class: "ms-files" }, el("h4", { text: FILES }), el("ul", {}, entry.files.map((f) => el("li", {}, el("code", { class: "ms-path" }, breaking(f.path)), `, ${fileFact(f.size)}`))))
  ];
  return parts.filter((p) => p !== null);
}
function legalPart(t) {
  const text = TEXTS[t.licence];
  const label = legalLabel(t.licence);
  const title = el("strong", {}, whole(`${label}. `));
  if (!text) return [el("p", { class: "ms-read" }, title, NO_TEXT, address2(t.text))];
  const box6 = el(
    "div",
    { class: "ms-legal", tabindex: "0", role: "region", "aria-label": label },
    // The publisher's hard-wrapped lines flow as paragraphs. An indent stays, and an item's own number hangs in the margin.
    legalBlocks(text).map((b) => b.kind === "rule" ? el("hr") : el("p", { style: b.indent || b.hang ? `--in: ${b.indent}; --hang: ${b.hang}` : void 0, text: b.text }))
  );
  return [el("p", { class: "ms-read" }, title, SAME_TEXT, address2(t.text)), box6];
}
function termsPart(entry, missing2, user2, button) {
  const heading = named(el("h4", { tabindex: "-1", text: KNOW }));
  const agree = el("button", { type: "button", class: "ms-go ms-agree", text: button });
  const notNow = el("button", { type: "button", class: "ms-not-now", text: NOT_NOW });
  const root = el(
    "section",
    { class: "ms-terms", "aria-labelledby": heading.id },
    heading,
    el("ul", { class: "ms-know-lines" }, [...knowLines(entry), ...becauseLines(entry, missing2)].map((line2) => el("li", {}, whole(line2)))),
    missing2.map(legalPart),
    el("p", { class: "ms-records" }, whole(recordsLine(user2, namesOf(missing2), button))),
    el("div", { class: "ms-buttons" }, agree, notNow)
  );
  return { root: named(root), heading, agree, notNow };
}
function barsPart(entry, bars, ticking) {
  return el(
    "ul",
    { class: ticking ? "ms-bars ms-ticking" : "ms-bars" },
    entry.files.map((f, i) => {
      const bar4 = bars[i] ?? "empty";
      return el(
        "li",
        { class: "ms-file", "data-bar": bar4, style: `--i: ${i}` },
        el("code", { class: "ms-path" }, breaking(f.path)),
        el("span", { class: "ms-size", text: size(f.size) }),
        el("span", { class: "ms-bar", "aria-hidden": "true" }, el("i")),
        el("span", { class: "ms-mark", "aria-hidden": "true", text: BAR_GLYPH[bar4] }),
        hidden(`: ${BAR_WORDS[bar4]}`)
      );
    })
  );
}
function faultPart(fault, button) {
  return el(
    "div",
    { class: "ms-fault" },
    el("p", { class: "ms-error", text: fault.sentence }),
    fault.said ? el("details", { class: "ms-said" }, el("summary", { text: SAID }), el("p", {}, el("code", {}, breaking(fault.said)))) : null,
    button ? el("div", { class: "ms-buttons" }, button) : null
  );
}

// demo/web/src/learn/run.ts
init_esm();
init_esm2();
init_dom();
init_keep();
init_errors();

// demo/web/src/learn/call.ts
init_dom();
function typeOf(f) {
  const one2 = () => {
    if (f.message) return f.message.name;
    if (f.enum) return f.enum.name;
    return f.scalar === void 0 ? "" : SCALAR[f.scalar] ?? "";
  };
  if (f.fieldKind === "list") return `repeated ${one2()}`;
  if (f.fieldKind === "map") return `map<${SCALAR[f.mapKey] ?? "?"}, ${f.mapKind === "message" ? f.message.name : f.mapKind === "enum" ? f.enum.name : SCALAR[f.scalar] ?? "?"}>`;
  return one2();
}
var SCALAR = {
  1: "double",
  2: "float",
  3: "int64",
  4: "uint64",
  5: "int32",
  6: "fixed64",
  7: "fixed32",
  8: "bool",
  9: "string",
  12: "bytes",
  13: "uint32",
  15: "sfixed32",
  16: "sfixed64",
  17: "sint32",
  18: "sint64"
};
var SHOWN = 4;
var DEPTH = 4;
function quoted(text) {
  return `"${text.length > 80 ? `${text.slice(0, 79)}\u2026` : text}"`;
}
function bytes2(b) {
  try {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(b);
    for (const ch of text) if (ch < " " && ch !== "\n" && ch !== "\r" && ch !== "	") return `${b.length} bytes`;
    return quoted(text);
  } catch {
    return `${b.length} bytes`;
  }
}
function one(f, v, depth) {
  if (typeof v === "string") return quoted(v);
  if (v instanceof Uint8Array) return bytes2(v);
  if (typeof v === "number" && f.enum) return f.enum.value[v]?.name ?? String(v);
  if (typeof v === "number" || typeof v === "bigint" || typeof v === "boolean") return String(v);
  if (f.message && typeof v === "object" && v !== null) return depth >= DEPTH ? "{\u2026}" : `{${textOf(f.message, v, depth + 1)}}`;
  return "";
}
function valueOf(f, message, depth = 0) {
  let v = message[f.localName];
  if (f.oneof) {
    const chosen = message[f.oneof.localName];
    v = chosen?.case === f.localName ? chosen.value : void 0;
  }
  if (v === void 0 || v === null) return "";
  if (f.fieldKind === "list") {
    const items = v;
    if (!items.length) return "";
    const shown3 = items.slice(0, SHOWN).map((x) => one(f, x, depth));
    return `[${shown3.join(", ")}${items.length > SHOWN ? `, \u2026 ${items.length} in all` : ""}]`;
  }
  if (f.fieldKind === "map") {
    const entries = Object.entries(v);
    if (!entries.length) return "";
    const shown3 = entries.slice(0, SHOWN).map(([k, x]) => `${k}: ${one(f, x, depth)}`);
    return `{${shown3.join(", ")}${entries.length > SHOWN ? `, \u2026 ${entries.length} in all` : ""}}`;
  }
  const unset2 = v === "" || v === 0 || v === false || v === 0n || v instanceof Uint8Array && !v.length;
  if (unset2 && !f.oneof && !f.proto.proto3Optional) return "";
  return one(f, v, depth);
}
function textOf(desc, message, depth = 0) {
  const out = [];
  for (const f of desc.fields) {
    const s2 = valueOf(f, message, depth);
    if (s2) out.push(`${f.name}: ${s2}`);
  }
  return out.join(", ");
}
function fieldRows(schema, request) {
  const set3 = request;
  return schema.fields.map((f) => [f.name, typeOf(f), valueOf(f, set3) || "not set"]);
}
function callPanel(method, request) {
  return el(
    "div",
    { class: "turbo-call-body" },
    el("p", {}, "Method: ", el("code", { text: path2(method).slice(1) })),
    el("p", {}, "Request: ", el("code", { text: method.input.typeName }), ", sent as binary protobuf. Answer: ", el("code", { text: method.output.typeName }), "."),
    el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The request's fields" }, table(["field", "type", "this block sends"], fieldRows(method.input, request), "turbo-fields"))
  );
}

// demo/web/src/learn/run.ts
function failure2(e) {
  if (!(e instanceof ConnectError)) return { status: "", text: `This block could not make its call, and nothing was sent: ${e instanceof Error ? e.message : String(e)}` };
  const c = ConnectError.from(e);
  return { status: `${codeName(c.code).toUpperCase()}: ${c.rawMessage}`, text: explain(e).text };
}
function drawn(draw2) {
  try {
    draw2();
    return "";
  } catch (e) {
    return `The server answered, but this block could not draw it: ${e instanceof Error ? e.message : String(e)}`;
  }
}
function shown2(fill) {
  try {
    fill();
    return "";
  } catch (e) {
    return `This block cannot show the call for these settings: ${e instanceof Error ? e.message : String(e)}`;
  }
}
var open2 = /* @__PURE__ */ new Set();
var boxesDrawn = 0;
function named2(name, reset2, box6) {
  boxesDrawn += 1;
  box6.id = `turbo-box-${boxesDrawn}`;
  return el("div", { class: "turbo-lines" }, el("span", {}, el("label", { for: box6.id }, name), " ", reset2), box6);
}
if (typeof addEventListener === "function") addEventListener("pagehide", () => open2.forEach((c) => c.abort()));
var LEAD_LINES = 6;
var WRAP = 90;
var MOST_ROWS = 12;
function rows2(lines2) {
  return lines2.reduce((n2, line2) => n2 + Math.max(1, Math.ceil(line2.length / WRAP)), 0);
}
var HEADROOM = 16;
function reach(top, bottom, height) {
  const hidden3 = bottom + HEADROOM - height;
  if (hidden3 <= 0 || top <= HEADROOM) return 0;
  return Math.min(hidden3, top - HEADROOM);
}
function reveal2(answer3, from2 = answer3) {
  if (typeof scrollBy !== "function" || typeof answer3.getBoundingClientRect !== "function") return;
  const box6 = answer3.getBoundingClientRect();
  const top = typeof from2.getBoundingClientRect === "function" ? Math.min(box6.top, from2.getBoundingClientRect().top) : box6.top;
  const down2 = reach(top, box6.bottom, innerHeight);
  if (down2 <= 0) return;
  const calm = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  scrollBy({ top: down2, behavior: calm ? "auto" : "smooth" });
}
function tripLine(ms) {
  const took2 = Math.round(ms) < 1e3 ? `${Math.max(1, Math.round(ms))} ms` : elapsed(ms);
  return `Answered in ${took2}, measured in this browser: the round trip through the workbench.`;
}
async function once2(recipe2, settings, ctx, name) {
  const request = recipe2.request(settings, ctx);
  const source = ctx.source;
  const reply = source.kind === "live" ? await recipe2.call(request, ctx) : fromBinary(recipe2.method.output, await source.bytes(name));
  return { request, reply };
}
function mount(block, recipe2, page2) {
  const chosen = {};
  const settings = () => settingsOf(block.attributes, chosen);
  const context = (signal) => ({ ...page2.context, signal });
  const never = new AbortController().signal;
  const why = [...page2.unmet];
  const own4 = recipe2.off(settings(), context(never));
  if (own4 && !why.length) why.push(own4);
  const run4 = el("button", { type: "button", class: "turbo-run", text: "Run" });
  run4.disabled = why.length > 0;
  const stop6 = el("button", { type: "button", class: "turbo-stop", text: "Stop" });
  stop6.hidden = true;
  const status3 = el("span", { class: "turbo-status", role: "status" });
  const answer3 = el("div", { class: "turbo-answer" });
  const call = el("details", { class: "turbo-call" }, el("summary", { text: "Show the call" }));
  const body2 = el("div", {});
  call.append(body2);
  let looks = 0;
  const showCall = () => {
    const fill = () => {
      const why2 = shown2(() => body2.replaceChildren(callPanel(recipe2.method, recipe2.request(settings(), context(never)))));
      if (why2) body2.replaceChildren(el("p", { text: why2 }));
    };
    if (!recipe2.ready) return fill();
    const look = ++looks;
    const cannot = (e) => body2.replaceChildren(el("p", { text: `This block cannot show the call for these settings: ${e instanceof Error ? e.message : String(e)}` }));
    recipe2.ready(settings(), context(never)).then(
      () => void (look === looks && fill()),
      (e) => void (look === looks && cannot(e))
    );
  };
  call.addEventListener("toggle", () => call.open && showCall());
  const example = block.querySelector(":scope > details.turbo-example");
  let rust = block.querySelector(":scope > .turbo-live .turbo-rust");
  if (example) {
    const parts = [...example.children].filter((part3) => part3.tagName !== "SUMMARY");
    rust = el("div", { class: "turbo-rust" }, el("p", { class: "turbo-rust-title", text: example.querySelector("summary")?.textContent ?? "" }), parts);
    example.remove();
  }
  if (rust) call.append(rust);
  const command = rust?.querySelector("p code") ?? null;
  const showCommand = () => void (command && (command.textContent = commandOf(block.dataset.turboName ?? "", block.attributes, chosen)));
  const lineKeys = [];
  const empty = () => lineKeys.some((k) => !settings().all(k).length);
  let running4 = null;
  let revision = 0;
  const changed2 = (key4, values) => {
    chosen[key4] = values;
    showCommand();
    if (call.open) showCall();
    revision++;
    running4?.abort();
    answer3.replaceChildren();
    run4.disabled = running4 !== null || empty();
    status3.className = "turbo-status";
    status3.textContent = empty() ? "Write at least one line to run." : "Changed. Press Run.";
  };
  const picks = [];
  const boxes = [];
  const fits = [];
  let lessonLines = 0;
  for (const p of why.length ? [] : recipe2.picks(settings(), context(never))) {
    if (p.kind === "choice") {
      if (p.options.length < 2) continue;
      const select5 = el("select", {}, p.options.map((o) => el("option", { value: o.value, text: o.label })));
      chosen[p.key] = [p.options[0].value];
      select5.addEventListener("change", () => changed2(p.key, [select5.value]));
      picks.push(el("label", { class: "turbo-pick" }, `${p.label} `, select5));
    } else if (p.kind === "line") {
      if (!p.optional) lineKeys.push(p.key);
      lessonLines += 1;
      const box6 = el("input", { type: "text", class: "turbo-line", spellcheck: "false", autocomplete: "off" });
      box6.value = p.value;
      const reset2 = el("button", { type: "button", class: "turbo-reset", text: "The lesson's own" });
      reset2.hidden = true;
      const read = () => {
        reset2.hidden = box6.value === p.value;
        changed2(p.key, box6.value.trim() ? [box6.value] : []);
      };
      box6.addEventListener("input", read);
      box6.addEventListener("keydown", (e) => e.key === "Enter" && !e.isComposing && run4.click());
      reset2.addEventListener("click", () => {
        box6.value = p.value;
        read();
      });
      boxes.push(named2(p.label, reset2, box6));
    } else {
      lineKeys.push(p.key);
      lessonLines += rows2(p.values);
      const box6 = el("textarea", { spellcheck: "false" });
      box6.value = p.values.join("\n");
      const fit = () => {
        box6.rows = Math.min(MOST_ROWS, Math.max(2, rows2(box6.value.split("\n"))));
        while (box6.rows < MOST_ROWS && box6.scrollHeight > box6.clientHeight) box6.rows += 1;
      };
      fit();
      fits.push(fit);
      const reset2 = el("button", { type: "button", class: "turbo-reset", text: "The lesson's own" });
      reset2.hidden = true;
      const read = () => {
        fit();
        reset2.hidden = box6.value === p.values.join("\n");
        changed2(p.key, p.whole ? textLines(box6.value) : linesOf(box6.value));
      };
      box6.addEventListener("input", read);
      box6.addEventListener("keydown", (e) => (e.ctrlKey || e.metaKey) && e.key === "Enter" && run4.click());
      reset2.addEventListener("click", () => {
        box6.value = p.values.join("\n");
        read();
      });
      boxes.push(named2(p.label, reset2, box6));
    }
  }
  showCommand();
  stop6.addEventListener("click", () => running4?.abort());
  run4.addEventListener("click", async () => {
    if (running4 || run4.disabled) return;
    const submitted = revision;
    const mine = new AbortController();
    running4 = mine;
    open2.add(mine);
    const ctx = context(mine.signal);
    run4.disabled = true;
    stop6.hidden = false;
    block.setAttribute("aria-busy", "true");
    const t0 = performance.now();
    const tick = setInterval(() => {
      if (submitted === revision) status3.textContent = `Running, ${elapsed(performance.now() - t0)}`;
    }, 200);
    status3.textContent = "Running";
    status3.className = "turbo-status";
    let drew = false;
    try {
      await recipe2.ready?.(settings(), ctx);
      if (submitted !== revision) return;
      if (recipe2.watch && ctx.source.kind === "live") {
        const watching2 = recipe2.watch(answer3, recipe2.request(settings(), ctx), settings(), ctx);
        reveal2(answer3, run4);
        const line2 = await watching2;
        if (submitted !== revision) return void answer3.replaceChildren();
        status3.textContent = line2;
        drew = true;
        return;
      }
      const { request, reply } = await once2(recipe2, settings(), ctx, block.dataset.turboName ?? "");
      if (submitted !== revision) return;
      if (mine.signal.aborted) {
        status3.textContent = "Stopped.";
        return;
      }
      const ms = performance.now() - t0;
      const broken2 = drawn(() => recipe2.draw(answer3, reply, request, ctx));
      if (broken2) {
        answer3.replaceChildren();
        status3.textContent = broken2;
        status3.className = "turbo-status turbo-error";
      } else {
        status3.textContent = ctx.source.kind === "live" ? tripLine(ms) : "A recorded answer: nothing was sent.";
        drew = true;
      }
    } catch (e) {
      if (submitted !== revision) return;
      if (cancelled(e) || mine.signal.aborted) {
        status3.textContent = "Stopped.";
      } else {
        const failed2 = failure2(e);
        status3.textContent = failed2.text;
        status3.className = "turbo-status turbo-error";
        answer3.replaceChildren(failed2.status ? el("p", { class: "turbo-error" }, "The call failed with ", el("code", { text: failed2.status })) : "");
      }
    } finally {
      clearInterval(tick);
      open2.delete(mine);
      running4 = null;
      run4.disabled = empty();
      stop6.hidden = true;
      block.removeAttribute("aria-busy");
      if (drew && call.open) showCall();
      if (drew) reveal2(answer3);
    }
  });
  const off2 = why.length ? el("p", { class: "turbo-off", text: `Off: ${why[0]}` }) : null;
  let onward2 = null;
  const home = document.querySelector("a.manual-workbench")?.getAttribute("href");
  const to2 = why.length || !home ? void 0 : recipe2.tab?.(settings(), context(never));
  if (to2) {
    const link2 = el("a", { href: `${home}#${to2.tab}`, title: `Opens the workbench's ${to2.label} tab with what this block holds, in place of what the tab held.`, text: `Open in the ${to2.label} tab` });
    const warning = el("span", { role: "alert" });
    const handover = (event2) => {
      warning.textContent = "";
      for (const [id, value] of Object.entries(recipe2.tab?.(settings(), context(never)).fields ?? {})) {
        remember(id, value);
        if (recall(id) !== value) {
          event2.preventDefault();
          warning.className = "turbo-error";
          warning.textContent = ` Your browser couldn't save this text. Copy it and paste it into the ${to2.label} tab.`;
          return;
        }
      }
    };
    link2.addEventListener("click", handover);
    link2.addEventListener("auxclick", (event2) => {
      if (event2.button === 1) handover(event2);
    });
    onward2 = el("p", { class: "turbo-open" }, link2, warning);
  }
  const controls = el("div", { class: "turbo-controls" }, picks, run4, stop6, status3);
  const lead = lessonLines > LEAD_LINES;
  const live = el("div", { class: lead ? "turbo-live turbo-lead" : "turbo-live" }, lead ? [controls, ...boxes] : [...boxes, controls], off2, answer3, call, onward2);
  block.querySelector(".turbo-live")?.remove();
  const fallback = block.querySelector(".turbo-fallback");
  if (fallback) fallback.after(live);
  else block.prepend(live);
  block.dataset.turboLive = why.length ? "off" : "on";
  for (const fit of fits) fit();
}

// demo/web/src/learn/pointing.ts
var last3 = /* @__PURE__ */ new Map();
var latest2 = "";
if (typeof document !== "undefined") {
  const note5 = (e) => {
    last3.set(e.pointerType, [e.clientX, e.clientY]);
    latest2 = e.pointerType;
  };
  document.addEventListener("pointermove", note5, true);
  document.addEventListener("pointerdown", note5, true);
}
function resting(at, x, y) {
  return at !== void 0 && at[0] === x && at[1] === y;
}
var rests = (e) => resting(last3.get(e.pointerType), e.clientX, e.clientY);
var lastPlace = () => last3.get(latest2);
var byFinger = () => latest2 === "touch";
var stray = (e) => e.pointerType === "touch" || latest2 === "touch" && rests(e);
var taps = 0;
var tapsRead = () => taps;
function onTap(part3, read) {
  let press2 = null;
  part3.addEventListener("pointerdown", (e) => void (press2 = e.pointerType === "mouse" ? null : e));
  part3.addEventListener("pointercancel", () => void (press2 = null));
  part3.addEventListener("click", () => {
    const tap = press2;
    press2 = null;
    if (!tap) return;
    taps++;
    read(tap);
  });
}
function listen(part3, over, read, leave, tap) {
  part3.addEventListener(over, (e) => stray(e) || read(e));
  part3.addEventListener("pointerleave", (e) => stray(e) || leave());
  if (tap) onTap(part3, tap);
}
function pointIn(area, read, leave, tap = read) {
  listen(area, "pointermove", read, leave, tap);
}

// demo/web/src/learn/rowwalk.ts
var walking = null;
var walkedRow = () => walking?.row();
if (typeof document !== "undefined") {
  const scrolled = (e) => {
    const walk2 = walking;
    if (walk2 === null || !rests(e) || walk2.box.contains(e.target)) return;
    e.target?.addEventListener(e.type, walk2.again, { once: true });
  };
  document.addEventListener("pointerenter", scrolled, true);
  document.addEventListener("pointerleave", scrolled, true);
}
function walkKey(count4, at, key4) {
  if (key4 === "Escape") return at === null ? void 0 : null;
  if (count4 <= 0) return void 0;
  switch (key4) {
    case "ArrowDown":
      return at === null ? 0 : Math.min(count4 - 1, at + 1);
    case "ArrowUp":
      return at === null ? 0 : Math.max(0, at - 1);
    case "Home":
      return 0;
    case "End":
      return count4 - 1;
    default:
      return void 0;
  }
}
function rowWalk(box6, rows4, point) {
  let all = [];
  let at = null;
  let from2 = null;
  let over = null;
  const me = { box: box6, row: () => at === null ? void 0 : all[at], again: () => void (at !== null && point(at, "keys")) };
  const go2 = (i) => {
    at = i;
    from2 = over = null;
    walking = i === null ? null : me;
    point(i, "keys");
    if (i !== null) all[i]?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  };
  const take2 = (next) => {
    all = next;
    at = from2 = over = null;
    for (const r of all) r.removeAttribute("tabindex");
  };
  take2(rows4);
  const rowOf = (e) => {
    const i = all.findIndex((r) => r.contains(e.target));
    return i < 0 ? null : i;
  };
  const hover = (e, i) => {
    if (stray(e) || at !== null && rests(e) || i === over) return;
    over = i;
    if (i === null && at !== null) point(at, "keys");
    else point(i, "over");
  };
  box6.addEventListener("pointerover", (e) => hover(e, rowOf(e)));
  box6.addEventListener("pointerleave", (e) => hover(e, null));
  onTap(box6, (press2) => {
    const i = rowOf(press2);
    if (i !== null) point(i, "tap");
  });
  box6.addEventListener("click", (e) => void (from2 = rowOf(e) ?? from2));
  box6.addEventListener("keydown", (e) => {
    const next = walkKey(all.length, at ?? from2, e.key);
    if (next === void 0) return;
    e.preventDefault();
    if (next !== null || at !== null) return go2(next);
    from2 = null;
    point(null, "tap");
  });
  box6.addEventListener("blur", () => {
    from2 = null;
    if (at !== null) go2(null);
  });
  return {
    rows: take2,
    at: () => at
  };
}

// demo/web/src/learn/modellog.ts
async function timed(add2, call, who2, send, answer3) {
  const t0 = performance.now();
  const row = { call, for: who2, answer: RUNNING, ms: null, failed: false };
  const again = add2(row);
  const over = (said3, failed2) => {
    Object.assign(row, { answer: said3, ms: performance.now() - t0, failed: failed2 });
    again();
  };
  try {
    const r = await send();
    over(answer3(r), false);
    return r;
  } catch (e) {
    const stopped = cancelled(e);
    over(stopped ? STOPPED : failure2(e).status || (e instanceof Error ? e.message : String(e)), !stopped);
    throw e;
  }
}
function callLog(rows4) {
  const summary = el("summary");
  const body2 = el("tbody", { role: "rowgroup" });
  const box6 = el("div", { class: "turbo-scroll ms-log-box", tabindex: "0", role: "group", "aria-label": LOG_TITLE });
  const root = el("details", { class: "ms-log" }, summary, box6);
  const drawn2 = [];
  const walk2 = rowWalk(box6, [], (k) => drawn2.forEach((r, i) => r.classList.toggle("lit", i === k)));
  const cell = (cls, ...parts) => el("td", { class: cls, role: "cell" }, ...parts);
  const newest = () => {
    if (root.open) box6.scrollTop = box6.scrollHeight;
  };
  const add2 = (r) => {
    const answer3 = cell("ms-answer");
    const time = cell("ms-took");
    const row = el("tr", { role: "row" }, cell("ms-n", String(drawn2.length + 1)), cell("ms-call", el("code", { text: r.call })), cell("ms-for", r.for), answer3, time);
    const fill = () => {
      row.classList.toggle("ms-running", r.ms === null);
      row.classList.toggle("ms-failed", r.failed);
      answer3.replaceChildren(...r.failed ? [el("span", { "aria-hidden": "true", text: "\u2715 " }), hidden(FAILED_CALL)] : [], ...breaking(r.answer));
      time.textContent = took(r.ms);
      if (row === drawn2[drawn2.length - 1]) newest();
    };
    drawn2.push(row);
    body2.append(row);
    walk2.rows(drawn2);
    summary.textContent = logSummary(drawn2.length);
    fill();
    return fill;
  };
  box6.append(el("table", { class: "ms-table", role: "table" }, el("thead", { role: "rowgroup" }, el("tr", { role: "row" }, LOG_HEAD.map((h) => el("th", { scope: "col", role: "columnheader", text: h })))), body2));
  summary.textContent = logSummary(0);
  for (const r of rows4) add2(r);
  return { root, add: add2, newest };
}

// demo/web/src/learn/modelresults.ts
init_dom();
var IN_MS = 800;
var APART_MS = 90;
function delay(i, n2) {
  return `--wait: ${Math.round(i * Math.min(APART_MS, IN_MS / Math.max(1, n2)))}ms`;
}
var head = (names2) => el("thead", {}, el("tr", {}, names2.map((h) => el("th", { scope: "col", text: h }))));
function rows3(cls, names2, cells, from2 = 0, of = cells.length) {
  return el("table", { class: `ms-rows ${cls}` }, head(names2), el("tbody", {}, cells.map((r, i) => el("tr", { class: "ms-in", style: delay(from2 + i, of) }, r.map((c) => el("td", {}, c))))));
}
var key3 = (names2, meanings, from2) => rows3("ms-key", names2, meanings.map((m) => [el("code", { text: m.term }), m.meaning]), from2, from2 + meanings.length);
function tree2(lines2) {
  const text = treeText(lines2);
  return el(
    "pre",
    { class: "ms-tree", tabindex: "0", role: "group", "aria-label": TREE_NAME },
    lines2.map((l, i) => [
      el("span", { class: "ms-in", style: delay(i, lines2.length) }, l.branch ? el("span", { class: "ms-branch", "aria-hidden": "true", text: l.branch }) : null, text[i].slice(l.branch.length)),
      i < lines2.length - 1 ? "\n" : null
    ])
  );
}
function every(e) {
  const all = [];
  const row = (cells) => {
    const r = el("tr", {}, cells.map((c, i) => el("td", { class: i ? void 0 : "ms-n", text: c })));
    all.push(r);
    return r;
  };
  const box6 = el(
    "div",
    { class: "turbo-scroll ms-every-box", tabindex: "0", role: "group", "aria-label": EVERY_WORD },
    el("table", { class: "ms-rows ms-every-table" }, head(e.head), e.groups.map((g) => el("tbody", {}, el("tr", { class: "ms-sentence" }, el("th", { scope: "rowgroup", colspan: String(e.head.length), text: g.title })), g.rows.map(row))))
  );
  rowWalk(box6, all, (k) => all.forEach((r, i) => r.classList.toggle("lit", i === k)));
  return el("details", { class: "ms-every" }, el("summary", { text: EVERY_WORD }), box6);
}
function drawResult(r) {
  const parts = [];
  if (r.kind === "embeddings") {
    parts.push(
      rows3(
        "ms-scores",
        SCORE_HEAD,
        r.rows.map((s2) => [
          [el("span", { class: "ms-n", text: `${s2.n} ` }), s2.words],
          el(
            "div",
            { class: "ms-score" },
            el("span", { class: "ms-cos", text: s2.cosine }),
            el("span", { class: "ms-track", "aria-hidden": "true" }, s2.share > 0 ? el("i", { style: `--share: ${s2.share.toFixed(4)}` }) : null),
            s2.closest ? el("span", { class: "ms-closest", text: CLOSEST2 }) : null
          )
        ])
      )
    );
  }
  if (r.kind === "pos") {
    const n2 = r.pairs.length + r.key.length;
    parts.push(
      el("ol", { class: "ms-pairs", "aria-label": PAIRS_NAME }, r.pairs.map((p, i) => el("li", { class: "ms-pair" }, el("span", { class: "ms-word", text: p.word }), el("code", { class: "ms-tag", style: delay(i, n2), text: p.tag })))),
      key3(TAG_HEAD, r.key, r.pairs.length),
      every(r.every)
    );
  }
  if (r.kind === "dependencies") parts.push(r.tree ? [tree2(r.tree), key3(LABEL_HEAD, r.key, 0)] : null, every(r.every));
  if (r.kind === "lemmas") parts.push(r.rows.length ? rows3("ms-lemmas", LEMMA_HEAD, r.rows.map((w) => [w.word, w.lemma])) : null, every(r.every));
  return el("section", { class: "ms-result", "data-kind": r.kind }, el("p", { class: "ms-line", text: r.line }), parts);
}

// demo/web/src/learn/modelsample.ts
init_dom();
var APART_MS2 = 350;
var REACH = 16;
var ORDER2 = ["sentence", "place", "date", "money"];
function drawSample(found2) {
  const spots = /* @__PURE__ */ new Map();
  const spot2 = (e, mark) => {
    const k = mark ?? -1;
    e.dataset.m = String(k);
    spots.set(k, [...spots.get(k) ?? [], e]);
    return e;
  };
  const text = el("p", { class: "ms-text", tabindex: "0", role: "group", "aria-label": SAMPLE_NAME });
  for (const piece of piecesOf(found2)) {
    if (piece.sentence !== null) text.append(spot2(el("span", { class: "ms-no", "data-in": "sentence", text: String(piece.sentence) }), null));
    let inner = [piece.text];
    if (piece.starts.length) {
      const cut2 = (piece.text + " ").indexOf(" ");
      const kinds2 = [...new Set(piece.starts.map((k) => found2.marks[k].kind))].join(" and ");
      inner = [el("span", { class: "ms-first" }, piece.text.slice(0, cut2), el("span", { class: "ms-kind", text: kinds2 })), piece.text.slice(cut2)];
    }
    for (const k of [...piece.marks].reverse()) inner = [spot2(el("span", { class: "ms-spot", "data-in": found2.marks[k].kind }, inner), k)];
    text.append(...inner);
  }
  const rows4 = rowsOf(found2);
  const walk2 = [];
  const table2 = el(
    "table",
    { class: "ms-found" },
    el(
      "tbody",
      {},
      rows4.map(
        (r) => el(
          "tr",
          { "data-in": r.kind },
          el("th", { scope: "row", text: r.label }),
          el(
            "td",
            {},
            r.items.length ? r.items.map((item, i) => {
              walk2.push(item.mark ?? -1);
              return [spot2(el("span", { class: "ms-find", text: item.text }), item.mark), i < r.items.length - 1 ? ", " : null];
            }) : NONE
          )
        )
      )
    )
  );
  const title = named(el("h3", { class: "ms-title", text: BUILT_IN }));
  const box6 = el("div", { class: "ms-found-box", tabindex: "0", role: "group", "aria-label": FOUND_NAME }, table2);
  const read = el("p", { class: "ms-sr", role: "status" });
  const card2 = el(
    "article",
    { class: "ms-card ms-built", "data-state": "ready", "aria-labelledby": title.id },
    el("div", { class: "ms-head" }, title, el("span", { class: "ms-state", "data-state": "ready" }, chipParts("ready"))),
    el("p", { class: "ms-what", text: BUILT_IN_WHAT }),
    box6,
    read
  );
  let held = null;
  let over = null;
  let shown3 = null;
  const light = () => {
    const next = over ?? held;
    if (next === shown3) return;
    if (shown3 !== null) for (const e of spots.get(shown3) ?? []) e.classList.remove("lit");
    if (next !== null) for (const e of spots.get(next) ?? []) e.classList.add("lit");
    shown3 = next;
  };
  const hold2 = (k) => {
    held = k;
    light();
    read.textContent = k === null ? "" : markReads(found2, k < 0 ? null : k);
  };
  const at = (e) => {
    const hit = e.target instanceof Element ? e.target.closest("[data-m]") : null;
    if (hit) return Number(hit.dataset.m);
    let best2 = null;
    let near = REACH;
    for (const [k, all] of spots) {
      for (const r of all.filter((x) => e.currentTarget.contains(x)).flatMap((x) => [...x.getClientRects()])) {
        const away3 = Math.hypot(Math.max(r.left - e.clientX, 0, e.clientX - r.right), Math.max(r.top - e.clientY, 0, e.clientY - r.bottom));
        if (away3 <= near) [best2, near] = [k, away3];
      }
    }
    return best2;
  };
  const inText = [-1, ...found2.marks.keys()].filter((k) => spots.has(k));
  for (const [area, order] of [[text, inText], [box6, walk2]]) {
    const hover = (hit) => {
      over = hit ? Number(hit.dataset.m) : null;
      light();
    };
    pointIn(area, (e) => hover(e.target?.closest?.("[data-m]")), () => hover(null), null);
    area.addEventListener("click", (e) => hold2(at(e)));
    area.addEventListener("blur", () => hold2(null));
    area.addEventListener("keydown", (e) => {
      if (!order.length) return;
      const now = held === null ? -1 : order.indexOf(held);
      const to2 = { ArrowRight: now + 1, ArrowDown: now + 1, ArrowLeft: Math.max(0, now - 1), ArrowUp: Math.max(0, now - 1), Home: 0, End: order.length - 1 };
      if (e.key === "Escape" && held !== null) hold2(null);
      else if (Object.hasOwn(to2, e.key)) hold2(order[Math.min(order.length - 1, to2[e.key])]);
      else return;
      e.preventDefault();
    });
  }
  const reveal3 = (kind) => {
    for (const root of [text, card2]) for (const e of root.querySelectorAll(`[data-in="${kind}"]`)) e.classList.add("in");
  };
  return {
    text,
    card: card2,
    async play(say2, signal) {
      const lines2 = rowSays(found2);
      if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
        ORDER2.forEach(reveal3);
        return say2(lines2[lines2.length - 1]);
      }
      for (const [i, kind] of ORDER2.entries()) {
        if (i) await new Promise((done) => setTimeout(done, APART_MS2));
        if (signal.aborted) return;
        reveal3(kind);
        say2(lines2[i]);
      }
    }
  };
}

// demo/web/src/learn/modelcards.ts
var working = /* @__PURE__ */ new WeakMap();
var TICK_MS = 250;
function drawModels(box6, read, ctx) {
  const before = working.get(box6);
  before?.stop.abort();
  const stop6 = new AbortController();
  ctx.signal.addEventListener("abort", () => stop6.abort(), { once: true });
  const signal = stop6.signal;
  const log = callLog(read.log);
  log.root.open = before?.log.open ?? false;
  working.set(box6, { stop: stop6, log: log.root });
  const add2 = (row) => {
    if (signal.aborted) return () => void 0;
    read.log.push(row);
    return log.add(row);
  };
  const saying = el("span");
  const why = named(el("span", { class: "ms-why" }));
  const line2 = el("p", { class: "turbo-says ms-says", role: "status", "aria-atomic": "false" }, saying, " ", why);
  const say2 = (text) => void (saying.textContent = text);
  const live = ctx.source.kind === "live";
  const user2 = read.acceptances?.user ?? "";
  const allowed = { user: user2, admin: read.acceptances?.admin ?? false, off: read.off, live: live && read.acceptances !== null };
  const notes = (read.catalog ? read.acceptances ? noticesOf(read.acceptances, read.off) : [] : [NO_CATALOG]).map((text) => named(el("p", { class: "ms-note", text })));
  const because = notes.map((n2) => n2.id).join(" ");
  const bundles2 = read.capabilities?.bundles ?? [];
  const served2 = bundles2.map((b) => b.name);
  const serving = el("p", { class: "ms-serving" });
  const drawServing = () => {
    const pills = served2.map((name, i) => el("span", { class: "ms-item" }, el("span", { class: "ms-pill", text: name }), i === served2.length - 1 ? "." : ", "));
    serving.replaceChildren(...served2.length ? [el("span", { class: "ms-label", text: `${SERVING} ` }), ...pills] : [servingLine([])]);
  };
  const entries = new Map((read.catalog?.entries ?? []).map((e) => [e.id, e]));
  let agreed = agreementsOf(read.acceptances);
  const cards = (read.catalog ? read.models : []).map((model3) => {
    const entry = entries.get(model3.id);
    const device = deviceOf(bundles2.find((b) => b.name === model3.name)?.execution);
    return { model: model3, entry, missing: missingOf(entry, agreed), installed: entry?.installed ?? false, doing: { kind: "idle" }, device };
  });
  const agreedNow = (all) => {
    agreed = all;
    for (const c of cards) c.missing = missingOf(c.entry, agreed);
  };
  const views2 = /* @__PURE__ */ new Map();
  const view = (c) => views2.get(c);
  const title = (c) => TITLES[c.model.kind];
  const dirs = /* @__PURE__ */ new Map();
  const queue = [];
  let busy2 = false;
  const drain = async () => {
    if (busy2) return;
    busy2 = true;
    for (let job = queue.shift(); job && !signal.aborted; job = queue.shift()) await job();
    busy2 = false;
    lock2();
  };
  let locked2 = false;
  const lock2 = () => {
    const reason = signal.aborted ? "" : runOff(cards, queue.length);
    why.textContent = reason;
    const block = box6.closest(".turbo-block");
    if (!block || locked2 === (reason !== "")) return;
    locked2 = reason !== "";
    const run4 = block.querySelector(".turbo-run");
    if (run4) {
      run4.disabled = locked2;
      if (locked2) run4.setAttribute("aria-describedby", why.id);
      else run4.removeAttribute("aria-describedby");
    }
    for (const b of block.querySelectorAll(".turbo-lines textarea, .turbo-lines input")) b.readOnly = locked2;
    for (const b of block.querySelectorAll(".turbo-reset")) b.disabled = locked2;
  };
  let counting = null;
  let timer;
  const tick = () => {
    if (!counting || signal.aborted) {
      clearInterval(timer);
      timer = void 0;
      return;
    }
    const text = counting.line(performance.now() - counting.t0);
    const now = view(counting.c).now;
    if (now.textContent !== text) now.replaceChildren(...whole(text));
  };
  const count4 = (c, text) => {
    counting = { c, t0: performance.now(), line: text };
    tick();
    timer ??= setInterval(tick, TICK_MS);
  };
  const drawCard = (c) => {
    const v = view(c);
    const inside = v.root.contains(document.activeElement);
    const state = stateOf(c, served2);
    v.root.dataset.state = state;
    v.chip.dataset.state = state;
    v.chip.replaceChildren(...chipParts(state));
    v.facts.replaceChildren(...factsParts(factsOf(c, agreed)));
    const asks = c.missing.length > 0;
    if (c.entry && v.from && v.asked !== asks) v.from.replaceChildren(...fromParts(c.entry, asks));
    v.asked = asks;
    const button = buttonOf(c, served2, allowed);
    const again = button && c.doing.kind === "failed" ? el("button", { type: "button", class: "ms-go ms-again" }) : null;
    v.button.hidden = !button || again !== null;
    const on = again ?? v.button;
    if (button) {
      on.textContent = button.label;
      on.disabled = !button.enabled;
      if (!button.enabled && because) on.setAttribute("aria-describedby", because);
      else on.removeAttribute("aria-describedby");
      on.onclick = () => button.does === "terms" ? v.open ? closeTerms(c) : openTerms(c) : start3(c);
      if (button.does === "terms") on.setAttribute("aria-expanded", String(v.open !== null));
      else on.removeAttribute("aria-expanded");
      if (v.open) on.setAttribute("aria-controls", v.open.root.id);
      else on.removeAttribute("aria-controls");
    }
    v.fault.replaceChildren(...c.doing.kind === "failed" ? [faultPart(c.doing.fault, again)] : []);
    if (counting?.c !== c) v.now.textContent = lineOf(c, served2);
    const lost = inside && (!v.root.contains(document.activeElement) || v.button.hidden && document.activeElement === v.button);
    if (again && !again.disabled && (lost || document.activeElement === v.root)) again.focus({ preventScroll: true });
    else if (lost) v.root.focus({ preventScroll: true });
  };
  const refresh3 = (...only) => {
    for (const c of only.length ? only : cards) drawCard(c);
    lock2();
  };
  const drawBars = (c, bars, ticking = false) => {
    view(c).bars.replaceChildren(...c.entry && bars.length ? [barsPart(c.entry, bars, ticking)] : []);
  };
  const closeTerms = (c) => {
    const v = view(c);
    if (!v.open) return;
    v.open = null;
    v.terms.replaceChildren();
    say2(says.closed(title(c)));
    drawCard(c);
    (v.button.hidden ? v.fault.querySelector(".ms-again") : v.button)?.focus();
  };
  const openTerms = (c) => {
    const v = view(c);
    if (!c.entry) return;
    const t = termsPart(c.entry, c.missing, user2, agreeLabel(c));
    v.open = t;
    t.agree.disabled = !mayWork(c, allowed);
    if (t.agree.disabled && because) t.agree.setAttribute("aria-describedby", because);
    t.agree.addEventListener("click", () => void agree(c));
    t.notNow.addEventListener("click", () => closeTerms(c));
    t.root.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      closeTerms(c);
    });
    v.terms.replaceChildren(t.root);
    say2(says.opened(title(c)));
    drawCard(c);
    t.heading.focus();
  };
  const fail = (c, fault) => {
    c.doing = { kind: "failed", fault };
    say2(says.ended(title(c), fault.sentence));
    refresh3(c);
  };
  const halted = (c, e) => {
    if (!signal.aborted && !cancelled(e)) return false;
    counting = null;
    c.doing = { kind: "idle" };
    if (!signal.aborted) refresh3(c);
    return true;
  };
  const agree = async (c) => {
    const e = c.entry;
    const v = view(c);
    if (!e || !v.open) return;
    const asked3 = [...c.missing];
    v.open = null;
    c.doing = { kind: "waiting" };
    v.root.focus({ preventScroll: true });
    v.terms.replaceChildren();
    refresh3(c);
    v.root.scrollIntoView({ block: "nearest" });
    let licence = "";
    try {
      const { acceptance: acceptance2 } = await Promise.resolve().then(() => (init_licences(), licences_exports));
      for (const t of asked3) {
        licence = t.licence;
        say2(says.agreeing(title(c), user2, licence));
        const r = await timed(add2, "RecordLicenceAcceptance", title(c), () => ctx.clients.catalog.recordLicenceAcceptance(acceptance2(e, t), { signal }), (x) => answers.recorded(x.user));
        agreedNow(recorded(agreed, t, r.acceptedAt));
        for (const other of cards.filter((x) => view(x).open && !x.missing.length)) {
          view(other).open = null;
          view(other).terms.replaceChildren();
        }
      }
    } catch (err) {
      if (!halted(c, err)) fail(c, agreeFault(err, licence, c.installed));
      return refresh3();
    }
    refresh3();
    start3(c);
  };
  const install = async (c, e, about) => {
    let bars = e.files.map(() => "empty");
    let messages = 0;
    let bytes4 = 0n;
    const moved = () => {
      drawBars(c, bars, about.verified);
      count4(c, (ms) => filesLine(bars, e.files, ms));
    };
    moved();
    try {
      await timed(
        add2,
        "InstallModel",
        title(c),
        async () => {
          for await (const u of ctx.clients.catalog.installModel({ artifactId: c.model.id }, { signal })) {
            messages++;
            if (u.update.case === "installed") dirs.set(c.model.id, u.update.value.dir);
            if (u.update.case !== "progress") continue;
            const p = u.update.value;
            const k = p.fileCount || e.files.length;
            const path3 = e.files[p.fileIndex]?.path ?? p.path;
            bars = foldBars(bars, p.stage, p.fileIndex);
            if (p.stage === 1 /* ADMITTED */) say2(says.admitted(title(c), p.bytes, e));
            if (p.stage === 2 /* DOWNLOADING */) {
              about.file = path3;
              say2(says.asked(title(c), p.fileIndex + 1, k, path3));
            }
            if (p.stage === 3 /* DOWNLOADED */) say2(says.arrived(title(c), p.fileIndex + 1, k, path3));
            if (p.stage === 4 /* VERIFIED */) {
              about.verified = true;
              bytes4 = p.bytes;
              say2(says.verified(title(c), k, p.bytes));
            }
            moved();
          }
          if (!dirs.has(c.model.id)) throw new Error(NO_DIR);
        },
        () => answers.installed(messages, bytes4)
      );
    } catch (err) {
      drawBars(c, failBars(bars));
      throw err;
    }
  };
  const load3 = async (c) => {
    const id = c.model.id;
    let dir = dirs.get(id);
    if (!dir) {
      const r = await timed(add2, "ListInstalledModels", title(c), () => ctx.clients.catalog.listInstalledModels({}, { signal }), (x) => answers.folder(x.models.some((m) => m.id === id)));
      dir = r.models.find((m) => m.id === id)?.dir;
      if (!dir) throw new Error(noFolder(id));
    }
    const bundle = dir;
    const send = async (how2) => {
      const device = how2 === "select" ? { selectDevice: true } : { deviceName: { backend: 1 /* CPU */, ordinal: 0 } };
      const r = await timed(
        add2,
        "LoadBundle",
        title(c),
        () => ctx.clients.analysis.loadBundle({ name: c.model.name, bundle, sessions: 1, ...device }, { signal }),
        (x) => answers.loaded(c.model.name, deviceOf(x.capabilities?.execution))
      );
      c.device = deviceOf(r.capabilities?.execution);
    };
    const how = deviceAsk(read.capabilities?.devices ?? []);
    try {
      await send(how);
    } catch (e) {
      if (how === "select" && e instanceof ConnectError && retryOnCpu(e.rawMessage)) await send("cpu");
      else if (!alreadyServed(e)) throw e;
    }
  };
  const ask3 = async (c, found3) => {
    const { kind, name } = c.model;
    if (kind === "embeddings") {
      const texts2 = [read.question, ...found3.sentences.map((s2) => s2.text)];
      const enc7 = new TextEncoder();
      const r = await timed(
        add2,
        "ModelInfer",
        title(c),
        () => ctx.clients.inference.modelInfer({ modelName: name, inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts2.length)], contents: { bytesContents: texts2.map((t) => enc7.encode(t)) } }] }, { signal }),
        (x) => answers.vectors(texts2.length, widthOf(x))
      );
      return scored(read.question, found3.sentences, r);
    }
    const request = create(AnalyzePipelineRequestSchema, { docId: "lesson", text: read.sample, model: name, steps: stepsOf(kind), typedResult: { view: 0, offsets: 0 /* UTF8 */ } });
    const typed2 = typedOf(await timed(add2, "AnalyzeDocumentProgressive", title(c), () => analyzed(request, { ...ctx, signal }), (x) => answers.words(annotationsOf(typedOf(x), "turbo:tokens").length, kind)));
    return { pos: taggedWords, dependencies: parsedWords, lemmas: lemmaWords }[kind](typed2);
  };
  const attempt = async (c, found3, first) => {
    const v = view(c);
    const nothing = notTried(c.model.kind, read.question, found3);
    if (nothing) {
      c.doing = { kind: "idle" };
      counting = null;
      v.result.replaceChildren(el("p", { class: "ms-line", text: nothing }));
      say2(says.ended(title(c), nothing));
      return refresh3(c);
    }
    c.doing = { kind: "trying" };
    v.result.replaceChildren();
    count4(c, (ms) => tryingLine(ms, first));
    say2(says.trying(title(c)));
    refresh3(c);
    let ended;
    try {
      const result2 = await ask3(c, found3);
      ended = result2.says;
      v.result.replaceChildren(drawResult(result2));
    } catch (err) {
      if (halted(c, err)) return;
      const fault = tryFault(err);
      const at = notServed(err) ? served2.indexOf(c.model.name) : -1;
      let again = null;
      if (at >= 0) {
        served2.splice(at, 1);
        drawServing();
      } else {
        again = el("button", { type: "button", class: "ms-go ms-again", text: TRY_AGAIN });
        again.addEventListener("click", () => {
          v.root.focus({ preventScroll: true });
          v.result.replaceChildren();
          queue.push(() => attempt(c, found3, false));
          void drain();
        });
      }
      ended = fault.sentence;
      v.result.replaceChildren(faultPart(fault, again));
    }
    counting = null;
    c.doing = { kind: "idle" };
    say2(says.ended(title(c), ended));
    refresh3(c);
  };
  const work = async (c) => {
    const e = c.entry;
    if (!e) return;
    const about = { id: c.model.id, name: c.model.name, user: user2, licences: e.terms.map((t) => t.licence), file: "", verified: false };
    view(c).result.replaceChildren();
    try {
      if (!c.installed) {
        c.doing = { kind: "installing" };
        say2(says.asking(title(c), c.model.id));
        refresh3(c);
        await install(c, e, about);
        c.installed = true;
      }
      if (!canLoad(e)) {
        counting = null;
        c.doing = { kind: "idle" };
        say2(says.ended(title(c), CANNOT_LOAD));
        return refresh3(c);
      }
      c.doing = { kind: "loading" };
      count4(c, loadingLine);
      say2(says.loading(title(c), c.model.name));
      refresh3(c);
      await load3(c);
      if (!served2.includes(c.model.name)) served2.push(c.model.name);
      drawServing();
    } catch (err) {
      if (halted(c, err)) return;
      counting = null;
      c.installed ||= about.verified;
      if (wantsAgreement(err)) agreedNow(without(agreed, e.terms));
      fail(c, c.doing.kind === "loading" ? loadFault(err, about) : installFault(err, about));
      return refresh3();
    }
    if (read.found) await attempt(c, read.found, true);
  };
  const start3 = (c) => {
    if (signal.aborted) return;
    if (busy2) {
      c.doing = { kind: "waiting" };
      say2(says.waiting(title(c)));
      refresh3(c);
    }
    queue.push(() => work(c));
    void drain();
  };
  for (const c of cards) {
    const heading = named(el("h3", { class: "ms-title", text: title(c) }));
    const v = {
      root: el("article", { class: "ms-card", "data-id": c.model.id, "data-kind": c.model.kind, tabindex: "-1", "aria-labelledby": heading.id }),
      chip: el("span", { class: "ms-state" }),
      button: el("button", { type: "button", class: "ms-go" }),
      facts: el("p", { class: "ms-facts" }),
      from: c.entry ? el("div", { class: "ms-from-body" }) : null,
      asked: null,
      bars: el("div", { class: "ms-slot" }),
      now: el("p", { class: "ms-now" }),
      fault: el("div", { class: "ms-slot" }),
      terms: el("div", { class: "ms-slot" }),
      result: el("div", { class: "ms-slot" }),
      open: null
    };
    v.root.append(
      el("div", { class: "ms-head" }, heading, v.chip, v.button),
      el("p", { class: "ms-what", text: c.model.sentence }),
      v.facts,
      ...v.from ? [el("details", { class: "ms-from" }, el("summary", { text: FROM }), v.from)] : [],
      v.bars,
      v.now,
      v.fault,
      v.terms,
      v.result
    );
    views2.set(c, v);
  }
  const sample = read.found ? drawSample(read.found) : null;
  drawServing();
  box6.replaceChildren(
    el("div", { class: "ms-run" }, notes, serving, sample ? [sample.text, sample.card] : null, cards.map((c) => view(c).root), line2, log.root)
  );
  for (const c of cards) drawCard(c);
  log.newest();
  if (!sample || !live) return;
  const found2 = read.found;
  void sample.play((text) => void (busy2 || say2(text)), signal).then(() => {
    if (signal.aborted) return;
    for (const c of cards) if (served2.includes(c.model.name) && c.doing.kind === "idle" && !view(c).result.childElementCount) queue.push(() => attempt(c, found2, false));
    lock2();
    return drain();
  });
}

// demo/web/src/learn/runs/models.ts
var WRITE_PATHS = {
  RecordLicenceAcceptance: path2(TurboCatalogService.method.recordLicenceAcceptance),
  InstallModel: path2(TurboCatalogService.method.installModel),
  LoadBundle: path2(AnalysisService.method.loadBundle)
};
var settled = /* @__PURE__ */ new WeakMap();
var alongside = /* @__PURE__ */ new WeakMap();
var sent = /* @__PURE__ */ new WeakMap();
function rowsFor(clients) {
  const rows4 = sent.get(clients) ?? [];
  sent.set(clients, rows4);
  return rows4;
}
function modelsRequest(settings) {
  const models5 = readModels(settings.all("model"));
  const sample = sampleOf(settings.all("text"));
  const request = create(ListModelCatalogRequestSchema);
  settled.set(request, { models: models5, sample, question: (settings.one("question") ?? "").trim() });
  return request;
}
function noCatalog(e) {
  return e instanceof ConnectError && e.code === Code.Unimplemented;
}
var models3 = recipe({
  method: TurboCatalogService.method.listModelCatalog,
  // Never off: the block says itself what is missing.
  off: () => "",
  picks: (settings) => [
    { kind: "lines", key: "text", label: "Sample", values: settings.all("text") },
    { kind: "line", key: "question", label: "Question", value: settings.one("question") ?? "", optional: true }
  ],
  request: (settings) => modelsRequest(settings),
  async call(request, ctx) {
    const rows4 = rowsFor(ctx.clients);
    const add2 = (r) => {
      rows4.push(r);
      return () => void 0;
    };
    const read = (call, send, answer4) => timed(add2, call, FOR_RUN, send, answer4);
    const { catalog: calls, analysis: analysis2 } = ctx.clients;
    const with_ = { signal: ctx.signal };
    let catalog2 = null;
    try {
      catalog2 = await read("ListModelCatalog", () => calls.listModelCatalog(request, with_), (r) => answers.catalog(r.entries.length));
    } catch (e) {
      if (!noCatalog(e)) throw e;
    }
    const acceptances = catalog2 && await read("ListLicenceAcceptances", () => calls.listLicenceAcceptances({}, with_), answers.agreements);
    const capabilities2 = await read("Capabilities", () => analysis2.capabilities({}, with_), (r) => answers.capabilities(r.bundles.length));
    const text = settled.get(request)?.sample ?? "";
    const steps2 = create(AnalyzePipelineRequestSchema, { docId: "lesson", text, steps: BUILT_IN_STEPS, typedResult: { view: 0, offsets: 0 /* UTF8 */ } });
    const found2 = await read("AnalyzeDocumentProgressive", async () => foundIn(typedOf(await analyzed(steps2, ctx))), answers.sample);
    const answer3 = catalog2 ?? create(ListModelCatalogResponseSchema);
    alongside.set(answer3, { catalog: catalog2, acceptances, capabilities: capabilities2, found: found2 });
    return answer3;
  },
  draw(box6, answer3, request, ctx) {
    const read = alongside.get(answer3) ?? { catalog: answer3, acceptances: null, capabilities: ctx.served, found: null };
    const set3 = settled.get(request) ?? { models: [], sample: "", question: "" };
    drawModels(box6, { ...read, ...set3, off: offCalls(ctx.forwarded, WRITE_PATHS), log: rowsFor(ctx.clients) }, ctx);
  }
});

// demo/web/src/learn/runs/offsets.ts
init_esm();
init_dom();
init_turbo_analysis_pb();
init_turbo_typed_annotations_pb();

// demo/web/src/viz/units.ts
var UNITS2 = ["utf8", "utf16", "codePoint"];
function bytesOf(codePoint2) {
  return codePoint2 < 128 ? 1 : codePoint2 < 2048 ? 2 : codePoint2 < 65536 ? 3 : 4;
}
function counts(text) {
  const out = { chars: [], utf8: [0], utf16: [0], codePoint: [0] };
  let [b, w, n2] = [0, 0, 0];
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    const lone = ch.length === 1 && cp >= 55296 && cp <= 57343;
    b += lone ? 3 : bytesOf(cp);
    w += ch.length;
    n2 += 1;
    out.chars.push(ch);
    out.utf8.push(b);
    out.utf16.push(w);
    out.codePoint.push(n2);
  }
  return out;
}
function charAt(c, unit2, offset) {
  const starts = c[unit2];
  let [lo, hi] = [0, starts.length - 1];
  while (lo < hi) {
    const mid = lo + hi >> 1;
    if (starts[mid] < offset) lo = mid + 1;
    else hi = mid;
  }
  if (starts[lo] !== offset) {
    throw new Error(offset < 0 || offset > starts[starts.length - 1] ? `offset ${offset} is outside the text` : `offset ${offset} is inside a character`);
  }
  return lo;
}

// demo/web/src/viz/charnames.ts
var NAMED2 = /* @__PURE__ */ new Map([
  [173, { name: "soft hyphen", label: "SHY" }],
  [160, { name: "no-break space", label: "NBSP" }],
  [8239, { name: "narrow no-break space", label: "NNBSP" }],
  [8203, { name: "zero width space", label: "ZWSP" }],
  [8204, { name: "zero width non-joiner", label: "ZWNJ" }],
  [8205, { name: "zero width joiner", label: "ZWJ" }],
  [8288, { name: "word joiner", label: "WJ" }],
  [65279, { name: "byte order mark", label: "BOM" }],
  [8206, { name: "left-to-right mark", label: "LRM" }],
  [8207, { name: "right-to-left mark", label: "RLM" }],
  [9, { name: "tab", label: "TAB" }],
  [10, { name: "line break", label: "LF" }],
  [13, { name: "carriage return", label: "CR" }],
  [12288, { name: "ideographic space", label: "IDSP" }]
]);
var COMBINING = /* @__PURE__ */ new Map([
  [769, "combining acute accent"],
  [768, "combining grave accent"],
  [770, "combining circumflex"],
  [775, "combining dot above"],
  [776, "combining diaeresis"],
  [803, "combining dot below"],
  [807, "combining cedilla"]
]);
var DOTTED = "\u25CC";
var cpOf = (ch) => ch.codePointAt(0);
function codePoint(ch) {
  return `U+${cpOf(ch).toString(16).toUpperCase().padStart(4, "0")}`;
}
function combining(ch) {
  return /^\p{M}$/u.test(ch);
}
function invisible(ch) {
  return /^\p{Cf}$/u.test(ch);
}
function white(ch) {
  return /^\s$/u.test(ch);
}
function labelled2(ch) {
  return NAMED2.has(cpOf(ch)) || invisible(ch) || white(ch) && ch !== " " || /^\p{Cc}$/u.test(ch);
}
function labelOf(ch) {
  return NAMED2.get(cpOf(ch))?.label ?? codePoint(ch);
}
function nameOf2(ch) {
  const cp = cpOf(ch);
  if (cp === 32) return "space";
  return NAMED2.get(cp)?.name ?? COMBINING.get(cp);
}
function glyphOf(ch) {
  if (labelled2(ch)) return labelOf(ch);
  if (combining(ch)) return DOTTED + ch;
  if (ch === " ") return "\xB7";
  return ch;
}
function named3(ch, many = false) {
  const name = nameOf2(ch) ?? "character";
  return `${name}${many ? "s" : ""} (${codePoint(ch)})`;
}
function article(name) {
  return /^[aeiou]/i.test(name) ? "an" : "a";
}
function escaped(text) {
  let out = "";
  for (const ch of text) {
    if (ch === " " || ch === "\n" || !(labelled2(ch) || combining(ch))) out += ch;
    else out += `\\u{${cpOf(ch).toString(16).toUpperCase()}}`;
  }
  return out;
}

// demo/web/src/viz/changes.ts
var KINDS2 = ["invisible", "space", "composed", "compatible", "case", "other"];
function hueOf(kind) {
  return KINDS2.indexOf(kind);
}
var chars = (s2) => [...s2];
function kindOf3(sent2, view, folded) {
  if (view === "" && sent2 !== "" && chars(sent2).every(invisible)) return "invisible";
  const both = sent2 + view;
  if (both !== "" && chars(both).every(white)) return "space";
  if (sent2.normalize("NFC") === view) return "composed";
  if (sent2.normalize("NFKC") === view) return "compatible";
  if (folded && sent2.toLowerCase() === view.toLowerCase()) return "case";
  return "other";
}
function list5(items) {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}
function some(items, others) {
  if (items.length <= 3) return list5(items);
  return list5([...items.slice(0, 2), others(items.length - 2)]);
}
function groups2(xs, key4) {
  const out = /* @__PURE__ */ new Map();
  for (const x of xs) {
    const k = key4(x);
    const g = out.get(k);
    if (g) g.n += 1;
    else out.set(k, { key: k, first: x, n: 1 });
  }
  return [...out.values()];
}
var plural = (n2, one2, many) => `${n2} ${n2 === 1 ? one2 : many}`;
var quoted2 = (s2) => `"${escaped(s2)}"`;
function whiteName(sent2, many) {
  const cs = chars(sent2);
  if (cs.length === 1) return named3(cs[0], many);
  const name = nameOf2(cs[0]);
  if (name && cs.every((c) => c === cs[0])) return `${many ? "runs" : "run"} of ${cs.length} ${name}s`;
  return `${many ? "runs" : "run"} of white space`;
}
function kindSays(kind, changes) {
  const total = changes.length;
  if (kind === "invisible") {
    const all = changes.flatMap((c) => chars(c.sent));
    const gs2 = groups2(all, (c) => c);
    const were = all.length === 1 ? "was" : "were";
    if (gs2.length > 3) {
      const others = gs2.length - 2;
      return `${all.length} characters a reader never sees were deleted: ${list5([named3(gs2[0].key, true), named3(gs2[1].key, true), plural(others, "other kind", "other kinds")])}.`;
    }
    return `${list5(gs2.map((g) => `${g.n} ${named3(g.key, g.n > 1)}`))}, which a reader never sees, ${were} deleted.`;
  }
  if (kind === "space") {
    const gs2 = groups2(changes, (c) => c.sent);
    const views2 = new Set(changes.map((c) => c.view));
    const verb = views2.size === 1 && views2.has(" ") ? total === 1 ? "became an ordinary space" : "became ordinary spaces" : views2.size === 1 && views2.has("") ? total === 1 ? "was deleted" : "were deleted" : "became plain white space";
    if (gs2.length > 3) {
      return `${plural(total, "stretch", "stretches")} of white space ${verb}: ${list5([whiteName(gs2[0].key, true), whiteName(gs2[1].key, true), plural(gs2.length - 2, "other kind", "other kinds")])}.`;
    }
    return `${list5(gs2.map((g) => `${g.n} ${whiteName(g.key, g.n > 1)}`))} ${verb}.`;
  }
  if (kind === "composed") {
    const two = changes.every((c) => chars(c.sent).length === 2);
    const how = two ? "two characters, a letter and its accent," : "a letter and separate accents,";
    const head2 = total === 1 ? `1 letter that was sent as ${how} became one` : `${total} letters that were sent as ${how} became one each`;
    const gs2 = groups2(changes, (c) => c.view).map((g) => g.key);
    return `${head2}: ${some(gs2.map(sentName), (k) => plural(k, "other", "others"))}.`;
  }
  if (kind === "compatible") {
    const gs2 = groups2(changes, (c) => `${c.sent}\0${c.view}`).map((g) => `${sentName(g.first.sent)} with ${viewName2(g.first.view)}`);
    const count4 = changes.flatMap((c) => chars(c.sent)).filter((c) => c.normalize("NFKC") !== c).length;
    const one2 = total === 1 && chars(changes[0].view).length === 1;
    return `${plural(count4, "compatibility character was", "compatibility characters were")} replaced with ${one2 ? "a plain character" : "plain characters"}: ${some(gs2, (k) => plural(k, "other", "others"))}.`;
  }
  if (kind === "case") {
    return total === 1 ? "1 capital letter became a small letter." : `${total} capital letters became small letters.`;
  }
  const gs = groups2(changes, (c) => `${c.sent}\0${c.view}`).map((g) => `${g.first.sent === "" ? "nothing" : sentName(g.first.sent)} to ${g.first.view === "" ? "nothing" : viewName2(g.first.view)}`);
  return `${plural(total, "other change", "other changes")}: ${some(gs, (k) => plural(k, "other", "others"))}.`;
}
function happened(kind, sent2, view) {
  const [n2, m] = [chars(sent2).length, chars(view).length];
  if (view === "") return "deleted";
  if (sent2 === "") return `${quoted2(view)} was added`;
  if (kind === "space") {
    if (chars(sent2).every((c) => c === " ") && view === " ") return `${n2} spaces became 1`;
    if (view === " ") return n2 === 1 ? "became a space" : `${n2} characters became a space`;
    return `became ${quoted2(view)}`;
  }
  if (kind === "composed") return `${n2} characters became ${m}`;
  if (kind === "compatible" || kind === "case") return `became ${view}`;
  return `became ${quoted2(view)}`;
}
var plainAscii = (text) => /^[\x21-\x7e]+$/.test(text);
function sentName(text) {
  const cs = chars(text);
  if (cs.length === 1) {
    const name = nameOf2(cs[0]);
    if (name) return `${article(name)} ${named3(cs[0])}`;
  }
  if (plainAscii(text)) return quoted2(text);
  return `${quoted2(text)} (${cs.map(codePoint).join(" ")})`;
}
function viewName2(text) {
  if (text === " ") return "a space";
  return sentName(text);
}
function hidden2(text) {
  return chars(text).some((c) => invisible(c) || white(c) && c !== " " && c !== "\n" || combining(c));
}
function pieces3(marks2, words2) {
  const out = [];
  let w = 0;
  const skip = (x) => {
    while (w < words2.length && words2[w].end <= x) w++;
  };
  marks2.forEach((m, k) => {
    if (m.kind !== "equal") {
      skip(m.lower.start);
      let word = null;
      for (let j = w; j < words2.length && words2[j].start <= m.lower.end; j++) {
        const s2 = words2[j];
        const empty = m.lower.start === m.lower.end;
        const inside = empty ? s2.start < m.lower.start && m.lower.start < s2.end : s2.start < m.lower.end && m.lower.start < s2.end;
        if (inside) {
          word = j;
          break;
        }
      }
      out.push({ upper: m.upper, lower: m.lower, mark: k, word });
      return;
    }
    const shift = m.upper.start - m.lower.start;
    let at = m.lower.start;
    while (at < m.lower.end) {
      skip(at);
      const s2 = words2[w];
      let end;
      let word = null;
      if (s2 && s2.start <= at) {
        end = Math.min(s2.end, m.lower.end);
        word = w;
      } else {
        end = Math.min(s2 ? s2.start : m.lower.end, m.lower.end);
      }
      out.push({ upper: { start: at + shift, end: end + shift }, lower: { start: at, end }, mark: null, word });
      at = end;
    }
  });
  return out;
}

// demo/web/src/viz/cardlayout.ts
function codeOf(cp) {
  return codePoint(String.fromCodePoint(cp));
}
function drawnAs(ch) {
  if (ch === " ") return { look: "space", label: "" };
  if (labelled2(ch)) return { look: "invisible", label: labelOf(ch) };
  if (combining(ch)) return { look: "combining", label: DOTTED + ch };
  return { look: "plain", label: ch };
}
function readable(text) {
  if (text === " ") return "a space";
  return [...text].map((ch) => {
    const d = drawnAs(ch);
    return d.look === "invisible" ? d.label : d.look === "combining" ? d.label : ch;
  }).join("");
}
function written2(text) {
  return [...text].map((ch) => drawnAs(ch).look === "invisible" || drawnAs(ch).look === "combining" ? `\\u{${ch.codePointAt(0).toString(16).toUpperCase()}}` : ch).join("");
}
var CARD = {
  /** The widest and narrowest cell, and the room between cells. */
  big: 40,
  small: 22,
  gap: 4,
  /** The row names' column, and the card's room at its right. */
  names: 44,
  right: 8,
  /** Below this width the row names stand above the rows. */
  narrow: 420,
  /** How many characters of context stand on each side. */
  context: 2,
  /** The band between the rows. */
  bridge: 46
};
function charsOf(text) {
  const out = [];
  let b = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    const n2 = ch.length === 1 && cp >= 55296 && cp <= 57343 ? 3 : bytesOf(cp);
    out.push({ ch, start: b, end: b + n2 });
    b += n2;
  }
  return out;
}
function cellsOf(text, span2) {
  const all = charsOf(text);
  let first = all.findIndex((c) => c.start >= span2.start);
  if (first < 0) first = all.length;
  let last4 = first;
  while (last4 < all.length && all[last4].end <= span2.end) last4++;
  const edges = /* @__PURE__ */ new Set([...all.map((c) => c.start), all.length ? all[all.length - 1].end : 0]);
  if (!edges.has(span2.start) || !edges.has(span2.end) || span2.end < span2.start) throw new Error(`bytes ${span2.start} to ${span2.end} do not fall between this text's characters`);
  let from2 = first;
  while (from2 > 0 && first - from2 < CARD.context && all[from2 - 1].ch !== "\n") from2--;
  let to2 = last4;
  while (to2 < all.length && to2 - last4 < CARD.context && all[to2].ch !== "\n") to2++;
  return all.slice(from2, to2).map((c, k) => {
    const d = drawnAs(c.ch);
    const i = from2 + k;
    return { ch: c.ch, code: codeOf(c.ch.codePointAt(0)), start: c.start, end: c.end, look: d.look, label: d.label, context: i < first || i >= last4 };
  });
}
var within = (inner, outer) => inner.start >= outer.start && inner.end <= outer.end;
function overlaps(a, b) {
  if (a.start === a.end) return a.start > b.start && a.start < b.end || b.start === b.end && a.start === b.start;
  if (b.start === b.end) return b.start > a.start && b.start < a.end;
  return a.start < b.end && b.start < a.end;
}
function changeOf(sent2, view) {
  if (view === "") return { kind: "deleted", label: "deleted" };
  if (sent2 === "") return { kind: "inserted", label: view === " " ? "a space added" : `${readable(view)} added` };
  if (view === " ") return { kind: "space", label: "became a space" };
  return { kind: "replaced", label: `became ${readable(view)}` };
}
function cardLayout(source, text, marks2, upper, lower, width, folds = /* @__PURE__ */ new Set()) {
  const enc7 = new TextEncoder();
  const [srcBytes, viewBytes] = [enc7.encode(source), enc7.encode(text)];
  const dec6 = new TextDecoder();
  const raw = [cellsOf(source, upper), cellsOf(text, lower)];
  const most = Math.max(1, raw[0].length, raw[1].length);
  const names2 = width < CARD.narrow ? "above" : "left";
  const left = names2 === "left" ? CARD.names : 4;
  const gap = width < CARD.narrow ? 3 : CARD.gap;
  const room = width - left - CARD.right;
  const size2 = Math.max(CARD.small, Math.min(CARD.big, Math.floor(room / most - gap)));
  const span2 = (n2) => n2 * (size2 + gap) - gap;
  const W6 = Math.max(width, left + span2(most) + CARD.right);
  const longest = Math.max(4, ...raw.flat().map((c) => c.code.length));
  const codeLines = longest * 5.7 + 6 <= size2 + gap ? 1 : 2;
  const rows4 = raw.map((cells, r) => {
    const x0 = left + (W6 - left - CARD.right - span2(cells.length)) / 2;
    const placed2 = cells.map((c, i) => ({ ...c, x: x0 + i * (size2 + gap) }));
    const own4 = placed2.filter((c) => !c.context);
    const s2 = r === 0 ? upper : lower;
    const edgeAt = (byte2) => {
      const at = placed2.findIndex((c) => c.start === byte2);
      if (at >= 0) return placed2[at].x - (at > 0 ? gap / 2 : 0);
      const before = placed2.findIndex((c) => c.end === byte2);
      if (before >= 0) return placed2[before].x + size2 + (before < placed2.length - 1 ? gap / 2 : 0);
      return x0 - gap / 2;
    };
    const ticks = own4.length ? [edgeAt(own4[0].start), ...own4.map((c) => edgeAt(c.end))] : [edgeAt(s2.start)];
    const numbers = s2.start === s2.end ? [{ x: edgeAt(s2.start), text: String(s2.start) }] : [{ x: edgeAt(s2.start), text: String(s2.start) }, { x: edgeAt(s2.end), text: String(s2.end) }];
    return { cells: placed2, span: s2, ticks, numbers };
  });
  const nameRoom = names2 === "above" ? 16 : 0;
  const rowOf = (side, lines2) => side + 12 + (lines2 === 2 ? 10 : 0) + 10 + 22;
  const rowH = rowOf(size2, codeLines);
  const tallest = Math.max(CARD.small, Math.min(CARD.big, Math.floor(room / (1 + 2 * CARD.context) - gap)));
  const tallestLines = 6 * 5.7 + 6 <= tallest + gap ? 1 : 2;
  const spare = 2 * (rowOf(tallest, tallestLines) - rowH);
  const top = [6 + nameRoom, 6 + nameRoom + rowH + 6 + CARD.bridge + spare + nameRoom];
  const bridge = [top[0] + rowH + 4, top[1] - 4 - nameRoom];
  const height = top[1] + rowH + 2;
  const extent2 = (r) => r.cells.length ? { start: r.cells[0].start, end: r.cells[r.cells.length - 1].end } : r.span;
  const [extUp, extLow] = [extent2(rows4[0]), extent2(rows4[1])];
  const joins = [];
  const wedges = [];
  const indexRange = (row, s2) => {
    const inside = row.cells.map((c, i) => c.start >= s2.start && c.end <= s2.end && c.end > c.start ? i : -1).filter((i) => i >= 0);
    if (inside.length) return [inside[0], inside[inside.length - 1] + 1];
    const after2 = row.cells.findIndex((c) => c.start >= s2.start);
    const at = after2 < 0 ? row.cells.length : after2;
    return [at, at];
  };
  const xRange = (row, [a, b]) => {
    if (b > a) return [row.cells[a].x, row.cells[b - 1].x + size2];
    const cells = row.cells;
    const x = a < cells.length ? cells[a].x - (a > 0 ? gap / 2 : 0) : cells.length ? cells[cells.length - 1].x + size2 : W6 / 2;
    return [x, x];
  };
  for (const m of marks2) {
    if (m.kind === "equal") {
      rows4[0].cells.forEach((c, i) => {
        if (c.start < m.upper.start || c.end > m.upper.end) return;
        const twin = m.lower.start + (c.start - m.upper.start);
        const j = rows4[1].cells.findIndex((d) => d.start === twin);
        if (j >= 0) joins.push({ from: i, to: j, context: c.context || rows4[1].cells[j].context });
      });
      continue;
    }
    if (!within(m.upper, extUp) || !within(m.lower, extLow)) continue;
    const context = !overlaps(m.upper, upper) && !overlaps(m.lower, lower);
    const u = indexRange(rows4[0], m.upper);
    const l = indexRange(rows4[1], m.lower);
    const [sent2, view] = [dec6.decode(srcBytes.subarray(m.upper.start, m.upper.end)), dec6.decode(viewBytes.subarray(m.lower.start, m.lower.end))];
    const { kind, label } = changeOf(sent2, view);
    const hue = kindOf3(sent2, view, m.by.some((v) => folds.has(v)));
    const [t, b] = [xRange(rows4[0], u), xRange(rows4[1], l)];
    wedges.push({ kind, hue, label, upper: u, lower: l, top: t, bottom: b, labelX: (t[0] + t[1] + b[0] + b[1]) / 4, lane: 0, context });
  }
  const wide = (w) => w.label.length * 6.4 + 8;
  wedges.sort((a, b) => a.labelX - b.labelX);
  for (let i = 1; i < wedges.length; i++) {
    const [p, w] = [wedges[i - 1], wedges[i]];
    if (w.labelX - p.labelX < (wide(p) + wide(w)) / 2 && p.lane === 0) w.lane = 1;
  }
  return { width: W6, height, size: size2, gap, names: names2, codeLines, rows: rows4, top, bridge, joins, wedges };
}
function sentOnly(c) {
  const [up, low] = c.rows;
  return { ...c, rows: [up, { cells: [], span: low.span, ticks: [], numbers: [] }], joins: [], wedges: [] };
}

// demo/web/src/viz/ladder.ts
function ladderCells(c) {
  return c.chars.map((ch, i) => {
    const d = drawnAs(ch);
    return {
      ch,
      look: d.look,
      label: d.label,
      code: codeOf(ch.codePointAt(0)),
      start: { utf8: c.utf8[i], utf16: c.utf16[i], codePoint: c.codePoint[i] },
      end: { utf8: c.utf8[i + 1], utf16: c.utf16[i + 1], codePoint: c.codePoint[i + 1] }
    };
  });
}
function widthIn(cell, unit2) {
  return cell.end[unit2] - cell.start[unit2];
}
var isSpace = (ch) => /\s/u.test(ch) && ch !== "\n";
function breaksOf(cells, words2) {
  const out = new Array(cells.length + 1).fill(null);
  const ends = new Set(words2.map((w) => w[1]));
  const starts = new Set(words2.map((w) => w[0]));
  for (let i = 1; i < cells.length; i++) {
    if (cells[i - 1].ch === "\n") out[i] = "must";
    else if (isSpace(cells[i - 1].ch) && !isSpace(cells[i].ch)) out[i] = "may";
    else if (ends.has(i) && starts.has(i)) out[i] = "may";
  }
  return out;
}
function lines(cells, breaks, perLine) {
  const n2 = cells.length;
  const per = Math.max(1, Math.floor(perLine));
  const out = [];
  let from2 = 0;
  while (from2 < n2) {
    let to2 = -1;
    for (let i = from2 + 1; i <= Math.min(n2, from2 + per); i++) {
      if (breaks[i] === "must") {
        to2 = i;
        break;
      }
      if (i === n2 || breaks[i] === "may") to2 = i;
    }
    if (to2 < 0) to2 = Math.min(n2, from2 + per);
    out.push([from2, to2]);
    from2 = to2;
  }
  return out;
}
var UNIT_NAME = {
  utf8: { row: "bytes", one: "byte", many: "bytes", long: "UTF-8 bytes" },
  utf16: { row: "UTF-16 units", one: "UTF-16 unit", many: "UTF-16 units", long: "UTF-16 units" },
  codePoint: { row: "code points", one: "code point", many: "code points", long: "code points" }
};
var SHAPES = { utf8: "square", utf16: "bar", codePoint: "dot" };
var HUES = { utf8: 0, utf16: 1, codePoint: 2 };
function unitRow(cells, unit2, asked3 = false) {
  return {
    key: unit2,
    name: UNIT_NAME[unit2].row,
    shape: SHAPES[unit2],
    hue: HUES[unit2],
    items: cells.map((c, i) => ({ from: i, to: i + 1, count: widthIn(c, unit2) })),
    numbered: true,
    note: asked3 ? "the server counted in these" : void 0
  };
}
function bandRow(key4, name, hue, runs2) {
  return { key: key4, name, shape: "band", hue, items: runs2.map((r) => ({ from: r.from, to: r.to, count: 1, label: r.label })), numbered: false };
}
function marksOf(row) {
  const out = [];
  let n2 = 0;
  row.items.forEach((it, item) => {
    for (let k = 0; k < it.count; k++) out.push({ item, from: it.from, to: it.to, k, of: it.count, n: n2++ });
  });
  return out;
}
function onLine(from2, to2, [a, b]) {
  const [x, y] = [Math.max(from2, a), Math.min(to2, b)];
  return y > x ? [x, y] : null;
}
function lineOf2(ls, at) {
  const i = ls.findIndex(([a, b]) => at >= a && at < b);
  return i >= 0 ? i : Math.max(0, ls.length - 1);
}

// demo/web/src/viz/offsetstory.ts
function wordsOf2(c, unit2, spans) {
  const out = [];
  for (const s2 of spans) {
    let from2, to2;
    try {
      [from2, to2] = [charAt(c, unit2, s2.start), charAt(c, unit2, s2.end)];
    } catch {
      return null;
    }
    if (to2 < from2) return null;
    out.push({ start: s2.start, end: s2.end, from: from2, to: to2, text: c.chars.slice(from2, to2).join("") });
  }
  return out;
}
function count2(n2, unit2) {
  return `${n2} ${n2 === 1 ? UNIT_NAME[unit2].one : UNIT_NAME[unit2].many}`;
}
var quoted3 = (ch) => `"${written2(ch)}"`;
function placesAt(c, i) {
  return { utf8: c.utf8[i], utf16: c.utf16[i], codePoint: c.codePoint[i] };
}
function story(c, words2, asked3) {
  const n2 = c.chars.length;
  const width = (i, u) => c[u][i + 1] - c[u][i];
  const firsts = [];
  const seen2 = /* @__PURE__ */ new Set();
  for (let i = 0; i < n2; i++) {
    if (width(i, "utf8") === 1) continue;
    const kind = `${width(i, "utf8")} ${width(i, "utf16")}`;
    if (seen2.has(kind)) continue;
    seen2.add(kind);
    firsts.push(i);
  }
  const frames = [];
  const lead = "An offset is a count from the start of the text.";
  if (!firsts.length) {
    frames.push({ says: `${lead} Every character of this text is one byte, one UTF-16 unit and one code point, so the three counts never differ.`, cursor: 0, focus: null });
  } else {
    frames.push({ says: `${lead} The server can count in three units, and for this text they do not agree.`, cursor: 0, focus: null });
    const first = firsts[0];
    if (first > 0) frames.push({ says: `Up to here every character is one byte, one UTF-16 unit and one code point, so all three counters read ${first}.`, cursor: first, focus: null });
    firsts.forEach((i, k) => {
      const [b, w] = [width(i, "utf8"), width(i, "utf16")];
      const still = w > 1 ? `, and it is still 1 code point` : "";
      const after2 = placesAt(c, i + 1);
      const read = k === 0 ? `${count2(after2.utf8, "utf8")}, ${count2(after2.utf16, "utf16")} and ${count2(after2.codePoint, "codePoint")}` : `${after2.utf8}, ${after2.utf16} and ${after2.codePoint}`;
      frames.push({ says: `${quoted3(c.chars[i])} takes ${count2(b, "utf8")} and ${count2(w, "utf16")}${still}. After it the counters read ${read}.`, cursor: i + 1, focus: null });
    });
  }
  if (words2.length) {
    const last4 = firsts.length ? firsts[firsts.length - 1] + 1 : n2;
    let w = words2.findIndex((x) => x.from >= last4);
    if (w < 0) w = words2.length - 1;
    const word = words2[w];
    const at = placesAt(c, word.from);
    frames.push({
      says: `The word "${written2(word.text)}" starts at byte ${at.utf8}, at UTF-16 unit ${at.utf16} and at code point ${at.codePoint}. The server was asked for ${UNIT_NAME[asked3].long} and gave ${word.start} to ${word.end}.`,
      cursor: word.from,
      focus: w
    });
  }
  frames.push({ says: "Choose another unit under Count in and run it again. The words stay where they are, and only their offsets change.", cursor: frames[frames.length - 1].cursor, focus: null });
  return frames;
}
function readsAt(c, words2, i) {
  const p = placesAt(c, i);
  const where2 = `byte ${p.utf8}, UTF-16 unit ${p.utf16}, code point ${p.codePoint}`;
  const ch = c.chars[i];
  const before = ch === void 0 ? `At the end of the text: ${where2}.` : ch === " " ? `Before a space: ${where2}.` : `Before ${quoted3(ch)}: ${where2}.`;
  const w = words2.find((x) => i >= x.from && i < x.to);
  return w ? `${before} ${wordReads(c, w)}` : before;
}
function wordReads(c, w) {
  const range2 = (u) => `${UNIT_NAME[u].many} ${c[u][w.from]} to ${c[u][w.to]}`;
  return `"${written2(w.text)}": ${UNITS2.map(range2).join(", ")}.`;
}

// demo/web/src/learn/clock.ts
init_dom();
function rest(frames, reduced, autoplay = false) {
  const n2 = Math.max(1, Math.floor(frames));
  return { frame: reduced ? n2 - 1 : 0, frames: n2, playing: autoplay && !reduced && n2 > 1 };
}
function press(c, p) {
  const last4 = c.frames - 1;
  const at = (frame) => Number.isFinite(frame) ? Math.min(last4, Math.max(0, Math.round(frame))) : c.frame;
  if (p === "play") return { ...c, frame: c.frame >= last4 ? 0 : c.frame, playing: last4 > 0 };
  if (p === "pause") return { ...c, playing: false };
  if (p === "step") return { ...c, frame: at(c.frame + 1), playing: false };
  if (p === "back") return { ...c, frame: at(c.frame - 1), playing: false };
  if (p === "tick") return c.playing ? { ...c, frame: at(c.frame + 1), playing: c.frame + 1 < last4 } : c;
  return { ...c, frame: at(p.seek), playing: false };
}
var MS_PER_WORD = 260;
var wordsOf3 = (sentence4) => sentence4.split(/\s+/).filter(Boolean);
function fresh(sentence4, before) {
  const had = /* @__PURE__ */ new Map();
  for (const word of wordsOf3(before)) had.set(word, (had.get(word) ?? 0) + 1);
  let count4 = 0;
  for (const word of wordsOf3(sentence4)) {
    const left = had.get(word) ?? 0;
    if (left > 0) had.set(word, left - 1);
    else count4 += 1;
  }
  return count4;
}
function readingTimes(sentences, present, move2) {
  return sentences.map((sentence4, k) => Math.max(present, move2 + MS_PER_WORD * fresh(sentence4, k > 0 ? sentences[k - 1] : "")));
}
function reading2(c) {
  return `Frame ${c.frame + 1} of ${c.frames}`;
}
function clock(frames, draw2, options2 = {}) {
  const reduced = options2.reduced ?? matchMedia("(prefers-reduced-motion: reduce)").matches;
  let state = rest(frames, reduced, options2.autoplay);
  const play = el("button", { type: "button", class: "turbo-play", text: "Play" });
  play.hidden = reduced || state.frames < 2;
  const back = el("button", { type: "button", class: "turbo-back", text: "Back" });
  const step = el("button", { type: "button", class: "turbo-step", text: "Step" });
  const scrub = el("input", { type: "range", min: "0", max: String(state.frames - 1), step: "1", "aria-label": `${options2.label ?? "Figure"}: frame` });
  const says2 = el("span", { class: "turbo-frame", role: "status" });
  const root = el("div", { class: "turbo-clock" }, play, back, step, scrub, says2);
  let timer = null;
  const stays = (frame) => options2.times?.[frame] ?? options2.ms ?? 700;
  const show4 = (next) => {
    const moved = next.frame !== state.frame;
    state = next;
    play.textContent = state.playing ? "Pause" : "Play";
    scrub.value = String(state.frame);
    says2.textContent = reading2(state);
    scrub.setAttribute("aria-valuetext", reading2(state));
    back.disabled = state.frame === 0;
    step.disabled = state.frame === state.frames - 1;
    if (state.playing && (timer === null || moved)) {
      if (timer !== null) clearTimeout(timer);
      timer = setTimeout(() => {
        timer = null;
        if (root.isConnected) show4(press(state, "tick"));
        else show4(press(state, "pause"));
      }, stays(state.frame));
    } else if (!state.playing && timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    if (moved) draw2(state.frame);
  };
  play.addEventListener("click", () => show4(press(state, state.playing ? "pause" : "play")));
  back.addEventListener("click", () => show4(press(state, "back")));
  step.addEventListener("click", () => show4(press(state, "step")));
  scrub.addEventListener("input", () => show4(press(state, { seek: Number(scrub.value) })));
  draw2(state.frame);
  show4(state);
  return root;
}

// demo/web/src/learn/ladder.ts
init_dom();

// demo/web/src/learn/sumstrip.ts
init_dom();

// demo/web/src/learn/tween.ts
function share2(elapsed2, ms) {
  if (!(ms > 0)) return 1;
  return Math.min(1, Math.max(0, elapsed2 / ms));
}
function move(ms, step, alive = () => true, done = () => {
}) {
  if (!(ms > 0)) {
    step(1);
    done();
    return { stop() {
    } };
  }
  let handle = 0;
  let start3 = -1;
  const tick = (now) => {
    if (!alive()) return;
    if (start3 < 0) start3 = now;
    const at = share2(now - start3, ms);
    step(at);
    if (at < 1) handle = requestAnimationFrame(tick);
    else done();
  };
  handle = requestAnimationFrame(tick);
  return { stop: () => cancelAnimationFrame(handle) };
}

// demo/web/src/learn/sumstrip.ts
var W5 = 660;
var RIGHT2 = W5 - 50;
var LABEL = 17;
var ROWS = [
  { top: 2, h: 66 },
  { top: 96, h: 66 },
  { top: 190, h: 62 },
  { top: 282, h: 132 }
];
var NAME_UNDER = 16;
var FOOT = NAME_UNDER + 4;
var TICK_Y = ROWS[2].top + LABEL + ROWS[2].h + 1;
var TOTAL_TOP = ROWS[3].top + LABEL;
function ease(t) {
  const u = Math.min(1, Math.max(0, t));
  return u < 0.5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2;
}

// demo/web/src/learn/ladder.ts
var LADDER = {
  big: 34,
  small: 25,
  /** The row names' column; below `narrow` the names move to the legend. */
  names: 104,
  narrow: 470,
  /** Room between two lines of the text. */
  between: 22,
  /** A row of marks, a row of marks with numbers, a row of bands. */
  row: 13,
  numbered: 27,
  band: 18
};
function ladder(cells, rows4, breaks, counters, label, reads) {
  const count4 = cells.length;
  const box6 = el("div", { class: "turbo-scroll turbo-ladder-box" });
  const counterEls = counters.map((c) => {
    const value = el("b", { class: "value", text: "0" });
    const item = el("span", { class: `counter hue-${c.hue}` }, el("i", { class: `turbo-mark ${c.shape} hue-${c.hue}` }), el("span", { class: "name", text: c.name }), value);
    if (c.note) item.append(el("span", { class: "note", text: c.note }));
    return { item, value, shown: c.values[0] ?? 0 };
  });
  const counterRow = el("div", { class: "turbo-counters", "aria-hidden": "true" }, counterEls.map((c) => c.item));
  const legend2 = el(
    "p",
    { class: "turbo-legend turbo-ladder-legend" },
    rows4.map((r) => el("span", { class: r.note ? "asked" : void 0 }, el("i", { class: `turbo-mark ${r.shape} hue-${r.hue}` }), r.note ? `${r.name}, ${r.note}` : r.name))
  );
  const root = el("div", { class: "turbo-ladder-wrap" }, counterRow, legend2, box6);
  let place4 = 0;
  let theirs = false;
  let lit = null;
  let tell = () => {
  };
  let moving = null;
  let rolling = null;
  let drawn2 = 0;
  let spotOf = () => ({ line: 0, x: 0 });
  let cellAt = () => null;
  let cursor = null;
  let lineTops = [];
  let lineH = 0;
  let bandEls = [];
  let cellEls = [];
  let figure5 = null;
  const layout2 = () => {
    const width = Math.max(280, Math.floor(box6.clientWidth || 640));
    drawn2 = width;
    const narrow = width < LADDER.narrow;
    root.classList.toggle("narrow", narrow);
    const left = narrow ? 2 : LADDER.names;
    const room = width - left - 4;
    const size2 = Math.max(LADDER.small, Math.min(LADDER.big, Math.floor(room / Math.max(1, Math.min(count4, 18)))));
    const per = Math.max(4, Math.floor(room / size2));
    const ls = lines(cells, breaks, per);
    const heights = rows4.map((r) => r.shape === "band" ? LADDER.band : r.numbered ? LADDER.numbered : LADDER.row);
    const charH = size2 + 4;
    lineH = charH + heights.reduce((a, b) => a + b, 0);
    const H3 = ls.length * lineH + (ls.length - 1) * LADDER.between + 14;
    lineTops = ls.map((_, i) => 8 + i * (lineH + LADDER.between));
    const xOf = (cell, line2) => left + (cell - ls[line2][0]) * size2;
    spotOf = (at) => {
      const line2 = lineOf2(ls, at);
      return { line: line2, x: xOf(Math.min(at, ls[line2][1]), line2) };
    };
    cellAt = (x, y) => {
      const line2 = lineTops.findIndex((t) => y >= t - LADDER.between / 2 && y < t + lineH + LADDER.between / 2);
      if (line2 < 0) return null;
      const [a, b] = ls[line2];
      return a + Math.max(0, Math.min(b - a, Math.floor((x - left) / size2)));
    };
    const fig = s("svg", { class: "turbo-ladder", viewBox: `0 0 ${width} ${H3}`, width, height: H3, tabindex: "0", role: "slider", "aria-label": label, "aria-valuemin": 0, "aria-valuemax": count4 });
    figure5 = fig;
    valueAt(place4);
    cellEls = [];
    bandEls = rows4.map(() => []);
    ls.forEach((line2, li) => {
      const top = lineTops[li];
      const g = s("g", { class: "line" });
      for (let i = line2[0]; i < line2[1]; i++) {
        const c = cells[i];
        const cg = s("g", { class: `cell look-${c.look}`, transform: `translate(${n(xOf(i, li))} ${top})` });
        cg.append(s("rect", { class: "box", x: 1, y: 0, width: size2 - 2, height: size2, rx: 5 }));
        const mid = size2 / 2;
        if (c.look === "space") cg.append(s("circle", { class: "space-dot", cx: mid, cy: mid, r: 1.6 }));
        else if (c.look === "invisible") cg.append(s("text", { class: "label", x: mid, y: mid + 3, "font-size": c.label.length > 4 ? 6.5 : 8 }, c.label));
        else cg.append(s("text", { class: "glyph", x: mid, y: mid + size2 * 0.2, "font-size": n(size2 * 0.56) }, c.label));
        g.append(cg);
        cellEls[i] = cg;
      }
      let y = top + charH;
      rows4.forEach((row, r) => {
        const h = heights[r];
        if (!narrow) g.append(s("text", { class: `row-name${row.note ? " asked" : ""}`, x: 4, y: n(y + 9) }, row.name));
        const rg = s("g", { class: `row shape-${row.shape} hue-${row.hue}` });
        if (row.shape === "band") {
          row.items.forEach((it, k) => {
            const part3 = onLine(it.from, it.to, line2);
            if (!part3) return;
            const band = s("rect", { class: "band", x: n(xOf(part3[0], li) + 2), y: n(y + 3), width: n((part3[1] - part3[0]) * size2 - 4), height: 9, rx: 4.5 });
            rg.append(band);
            bandEls[r][k] = band;
          });
        } else {
          for (const m of marksOf(row)) {
            const part3 = onLine(m.from, m.to, line2);
            if (!part3) continue;
            const x0 = xOf(m.from, li) + 3;
            const span2 = (m.to - m.from) * size2 - 6;
            const slot = span2 / m.of;
            const cx = x0 + slot * (m.k + 0.5);
            if (row.shape === "square") {
              const side = Math.min(6, slot - 1.5);
              rg.append(s("rect", { class: "mark", x: n(cx - side / 2), y: n(y + 2), width: n(side), height: n(side), rx: 0.8 }));
            } else if (row.shape === "bar") {
              rg.append(s("rect", { class: "mark", x: n(x0 + slot * m.k + 0.75), y: n(y + 2.5), width: n(slot - 1.5), height: 5, rx: 2.5 }));
            } else {
              rg.append(s("circle", { class: "mark", cx: n(cx), cy: n(y + 5), r: 2.6 }));
            }
            if (row.numbered && m.n > 0 && m.n % 10 === 0) {
              const tx = x0 + slot * m.k - 1.5;
              const half2 = String(m.n).length * 3.2 + 1;
              const lx = Math.min(Math.max(tx, half2), width - half2);
              rg.append(s("line", { class: "tick", x1: n(tx), x2: n(tx), y1: n(y + 1), y2: n(y + 10) }), s("text", { class: "num", x: n(lx), y: n(y + 19) }, String(m.n)));
            }
          }
        }
        g.append(rg);
        y += h;
      });
      fig.append(g);
    });
    if (narrow) fig.setAttribute("aria-description", rows4.map((r) => r.name).join(", "));
    cursor = s("g", { class: "cursor" });
    cursor.append(s("line", { x1: 0, x2: 0, y1: -4, y2: lineH + 2 }), s("path", { class: "head", d: "M-4.5 -8L4.5 -8L0 -3Z" }));
    fig.append(cursor);
    box6.replaceChildren(fig);
    wire(fig);
    placeCursor(spotOf(place4), 1);
    paintLit();
  };
  const placeCursor = (s2, opacity) => {
    if (!cursor) return;
    cursor.setAttribute("transform", `translate(${n(s2.x)} ${n(lineTops[s2.line] ?? 0)})`);
    cursor.style.opacity = n(opacity);
  };
  const paintLit = () => {
    rows4.forEach((row, r) => row.items.forEach((_, k) => bandEls[r][k]?.classList.toggle("lit", k === lit)));
    const band = rows4.findIndex((r) => r.shape === "band");
    const item = band >= 0 && lit !== null ? rows4[band].items[lit] : null;
    cellEls.forEach((c, i) => c?.classList.toggle("lit", !!item && i >= item.from && i < item.to));
  };
  const setCounters = (at, ms) => {
    rolling?.stop();
    const from2 = counterEls.map((c) => c.shown);
    const to2 = counters.map((c) => c.values[at] ?? 0);
    rolling = move(ms, (t) => {
      counterEls.forEach((c, i) => {
        c.shown = Math.round(from2[i] + (to2[i] - from2[i]) * ease(t));
        c.value.textContent = String(c.shown);
      });
    }, () => root.isConnected);
  };
  function valueAt(at) {
    figure5?.setAttribute("aria-valuenow", String(at));
    if (reads) figure5?.setAttribute("aria-valuetext", reads(at));
  }
  const go2 = (at, ms, byReader) => {
    const next = Math.max(0, Math.min(count4, at));
    const [a, b] = [spotOf(place4), spotOf(next)];
    place4 = next;
    theirs = byReader;
    moving?.stop();
    moving = move(ms, (t) => {
      const e = ease(t);
      if (a.line === b.line) placeCursor({ line: a.line, x: a.x + (b.x - a.x) * e }, 1);
      else if (t < 0.5) placeCursor(a, 1 - 2 * t);
      else placeCursor(b, 2 * t - 1);
    }, () => root.isConnected);
    setCounters(next, ms);
    valueAt(next);
    if (byReader) {
      const band = rows4.find((r) => r.shape === "band");
      const k = band ? band.items.findIndex((it) => next >= it.from && next < it.to) : -1;
      lit = k >= 0 ? k : null;
      paintLit();
      tell(next);
    }
  };
  const wire = (fig) => {
    let seen2 = null;
    const goTo = (e) => {
      const r = fig.getBoundingClientRect();
      if (r.width <= 0) return;
      const scale2 = drawn2 / r.width;
      const at = cellAt((e.clientX - r.left) * scale2, (e.clientY - r.top) * scale2);
      if (at !== null && (at !== place4 || !theirs)) go2(at, 160, true);
    };
    pointIn(
      fig,
      (e) => {
        const still = seen2 !== null && seen2[0] === e.clientX && seen2[1] === e.clientY;
        seen2 = [e.clientX, e.clientY];
        if (!still) goTo(e);
      },
      () => {
      },
      goTo
    );
    fig.addEventListener("keydown", (e) => {
      const band = rows4.find((r) => r.shape === "band");
      const starts = band ? band.items.map((i) => i.from) : [];
      const word = e.ctrlKey || e.altKey;
      let next = null;
      if (e.key === "ArrowRight") next = word ? starts.find((s2) => s2 > place4) ?? count4 : place4 + 1;
      else if (e.key === "ArrowLeft") next = word ? [...starts].reverse().find((s2) => s2 < place4) ?? 0 : place4 - 1;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = count4;
      if (next === null) return;
      e.preventDefault();
      go2(next, 220, true);
      const x = spotOf(place4).x * (fig.getBoundingClientRect().width / drawn2);
      if (x < box6.scrollLeft + 24 || x > box6.scrollLeft + box6.clientWidth - 24) box6.scrollLeft = x - box6.clientWidth / 2;
    });
  };
  new ResizeObserver(() => {
    if (Math.abs((box6.clientWidth || 640) - drawn2) > 1) layout2();
  }).observe(box6);
  layout2();
  return {
    root,
    show(at, focus, ms) {
      lit = focus;
      paintLit();
      go2(at, ms, false);
    },
    onMove(f) {
      tell = f;
    }
  };
}

// demo/web/src/learn/readbar.ts
var MARGIN = 8;
var CLEAR = 20;
function barEdge(line2, high, bar4, eye) {
  const near = line2.top < 0 ? "top" : "bottom";
  const far = near === "top" ? "bottom" : "top";
  const covers = (edge2) => eye !== null && (edge2 === "top" ? eye.top < bar4 + CLEAR : eye.bottom > high - bar4 - CLEAR);
  return covers(near) && !covers(far) ? far : near;
}
var reading3 = null;
var said = "";
var edge = null;
var away2 = false;
var readings = 0;
var keyed = false;
var clicking = false;
var roomy = /* @__PURE__ */ new Set();
var bar3 = null;
var replaced = null;
var asked2 = false;
function later() {
  if (asked2 || !reading3 && !bar3?.classList.contains("on")) return;
  asked2 = true;
  requestAnimationFrame(() => {
    asked2 = false;
    place3();
  });
}
function make() {
  const made = document.createElement("div");
  made.className = "turbo-readbar";
  made.setAttribute("aria-hidden", "true");
  document.body.append(made);
  return made;
}
function place3() {
  const area = reading3?.closest(".turbo-answer");
  if (!area) reading3 = null;
  if (reading3) reading3.style.minHeight = `${reading3.offsetHeight}px`;
  const high = innerHeight;
  const own4 = reading3?.getBoundingClientRect();
  const all = area?.getBoundingClientRect();
  if (!reading3 || !own4 || !all || away2 || own4.top >= 0 && own4.bottom <= high || all.bottom <= 0 || all.top >= high) {
    bar3?.classList.remove("on");
    edge = null;
    return;
  }
  bar3 ??= make();
  bar3.replaceChildren(...reading3.cloneNode(true).childNodes);
  bar3.style.left = `${all.left}px`;
  bar3.style.width = `${all.width}px`;
  if (!edge) {
    const row = keyed ? walkedRow()?.getBoundingClientRect() : null;
    const at = keyed ? void 0 : lastPlace();
    edge = barEdge(own4, high, bar3.offsetHeight + MARGIN, row ?? (at ? { top: at[1], bottom: at[1] } : null));
  }
  bar3.dataset.edge = edge;
  bar3.classList.add("on");
}
function keepInSight(line2, on) {
  if (!on) {
    if (reading3 !== line2) return;
    reading3 = null;
    return later();
  }
  readings++;
  const words2 = line2.textContent ?? "";
  if (reading3 !== line2 || said !== words2 || clicking) {
    away2 = false;
    edge = null;
  }
  if (reading3 !== line2) {
    const area = line2.closest(".turbo-answer");
    replaced ??= new MutationObserver(later);
    replaced.disconnect();
    if (area) replaced.observe(area, { childList: true });
  }
  reading3 = line2;
  roomy.add(line2);
  said = words2;
  later();
}
if (typeof document !== "undefined") {
  addEventListener("scroll", later, { passive: true });
  addEventListener("resize", () => {
    for (const line2 of roomy) line2.style.minHeight = "";
    roomy.clear();
    later();
  });
  const pointed = () => void (keyed = false);
  document.addEventListener("pointermove", pointed, true);
  document.addEventListener("pointerdown", pointed, true);
  document.addEventListener(
    "keydown",
    (e) => {
      keyed = true;
      if (e.key !== "Escape") return;
      away2 = true;
      later();
    },
    true
  );
  let before = 0;
  let tapped = 0;
  document.addEventListener("click", () => (before = readings, tapped = tapsRead(), clicking = true), true);
  document.addEventListener("click", (e) => {
    clicking = false;
    if (readings !== before) return;
    const again = tapsRead() !== tapped;
    if (!again && !byFinger() && reading3?.closest(".turbo-answer")?.contains(e.target)) return;
    away2 = !again;
    edge = null;
    later();
  });
}

// demo/web/src/learn/viewdoc.ts
init_esm();
init_turbo_analysis_pb();
init_turbo_typed_annotations_pb();

// demo/web/src/viz/views.ts
function decode(runs2) {
  const out = [];
  for (const r of runs2) {
    if (r.count < 1) throw new Error("an edit run holds no edit");
    if (r.parentWidth === 0 && r.childWidth === 0) throw new Error("an edit changes nothing");
    for (let k = 0; k < r.count; k++) {
      const p = r.parentStart + k * r.parentWidth;
      const c = r.childStart + k * r.childWidth;
      out.push({ parent: { start: p, end: p + r.parentWidth }, child: { start: c, end: c + r.childWidth } });
    }
  }
  return out;
}
function map(edits2, x, side, from2, to2) {
  let k = 0;
  let hi = edits2.length;
  while (k < hi) {
    const mid = k + hi >> 1;
    const end = from2(edits2[mid]).end;
    if (side === "start" ? end <= x : end < x) k = mid + 1;
    else hi = mid;
  }
  if (k < edits2.length) {
    const f = from2(edits2[k]);
    const t = to2(edits2[k]);
    if (f.start < x && x <= f.end && !(side === "start" && x === f.end)) return side === "start" ? t.start : t.end;
  }
  if (k === 0) return x;
  const prev = edits2[k - 1];
  return to2(prev).end + (x - from2(prev).end);
}
function toParent(edits2, x, side) {
  return map(edits2, x, side, (e) => e.child, (e) => e.parent);
}
function toChild(edits2, x, side) {
  return map(edits2, x, side, (e) => e.parent, (e) => e.child);
}
var ordered2 = (start3, end) => ({ start: Math.min(start3, end), end });
function spanToParent(edits2, s2) {
  return ordered2(toParent(edits2, s2.start, "start"), toParent(edits2, s2.end, "end"));
}
function spanToChild(edits2, s2) {
  return ordered2(toChild(edits2, s2.start, "start"), toChild(edits2, s2.end, "end"));
}
function find(views2, view) {
  const v = views2.find((x) => x.view === view);
  if (!v) throw new Error(`the answer has no view ${view}`);
  return v;
}
function line(views2, view) {
  const out = [find(views2, view)];
  while (out[out.length - 1].parent !== void 0) {
    if (out.length > views2.length) throw new Error("the views of the answer do not form a tree");
    out.push(find(views2, out[out.length - 1].parent));
  }
  return out;
}
function mapSpan(views2, from2, to2, s2) {
  if (s2.start < 0 || s2.end < s2.start || s2.end > find(views2, from2).len) throw new Error(`bytes ${s2.start} to ${s2.end} are not a span of view ${from2}`);
  const up = line(views2, from2);
  const down2 = line(views2, to2);
  const shared = up.findIndex((v) => down2.some((d) => d.view === v.view));
  const top = up[shared].view;
  let out = s2;
  for (const v of up.slice(0, shared)) out = spanToParent(v.edits, out);
  for (const v of down2.slice(0, down2.findIndex((d) => d.view === top)).reverse()) out = spanToChild(v.edits, out);
  return out;
}
function marks(views2, upper, lower) {
  const path3 = line(views2, lower);
  const at = path3.findIndex((v) => v.view === upper);
  if (at < 0) throw new Error(`view ${lower} is not made from view ${upper}`);
  const changed2 = [];
  for (const v of path3.slice(0, at)) {
    for (const e of v.edits) {
      changed2.push({ kind: "replaced", upper: mapSpan(views2, v.parent, upper, e.parent), lower: mapSpan(views2, v.view, lower, e.child), by: [v.view] });
    }
  }
  changed2.sort((a, b) => a.upper.start - b.upper.start || a.lower.start - b.lower.start || a.upper.end - b.upper.end);
  const merged = [];
  for (const m of changed2) {
    const last4 = merged[merged.length - 1];
    const same = last4 && last4.upper.start === m.upper.start && last4.upper.end === m.upper.end && last4.lower.start === m.lower.start && last4.lower.end === m.lower.end;
    if (last4 && (same || m.upper.start < last4.upper.end || m.lower.start < last4.lower.end)) {
      last4.upper = { start: Math.min(last4.upper.start, m.upper.start), end: Math.max(last4.upper.end, m.upper.end) };
      last4.lower = { start: Math.min(last4.lower.start, m.lower.start), end: Math.max(last4.lower.end, m.lower.end) };
      for (const view of m.by) if (!last4.by.includes(view)) last4.by.push(view);
    } else {
      merged.push({ ...m, by: [...m.by] });
    }
  }
  const out = [];
  let [u, l] = [0, 0];
  const equal = (uEnd, lEnd) => {
    if (uEnd - u !== lEnd - l) throw new Error("an unchanged stretch is not as long in one view as in the other");
    if (uEnd > u) out.push({ kind: "equal", upper: { start: u, end: uEnd }, lower: { start: l, end: lEnd }, by: [] });
  };
  for (const m of merged) {
    equal(m.upper.start, m.lower.start);
    const kind = m.upper.end === m.upper.start ? "inserted" : m.lower.end === m.lower.start ? "deleted" : "replaced";
    out.push({ ...m, kind, by: [...m.by].sort((a, b) => a - b) });
    [u, l] = [m.upper.end, m.lower.end];
  }
  equal(find(views2, upper).len, find(views2, lower).len);
  return out;
}

// demo/web/src/learn/viewdoc.ts
var WORDS = "turbo-tokenize:uax29-untyped";
var CLEAN = "turbo:normalize";
function unescaped(line2) {
  return line2.replace(/\\u\{([0-9a-fA-F]{1,6})\}/g, (whole2, hex2) => {
    const point = Number.parseInt(hex2, 16);
    return point > 1114111 || point >= 55296 && point <= 57343 ? whole2 : String.fromCodePoint(point);
  });
}
function textOf2(settings) {
  const lines2 = settings.all("text");
  if (!lines2.length) throw new Error("there is no text: write a line or more in the box");
  return lines2.map(unescaped).join("\n");
}
var FOLD = "turbo:normalize:case-fold";
function normalizersOf(settings) {
  const given = settings.all("step");
  const fold2 = settings.one("fold") ?? "no";
  if (fold2 !== "yes" && fold2 !== "no") throw new Error(`fold is ${fold2}, and it must be yes or no`);
  const out = given.length ? [...given] : [CLEAN];
  if (fold2 === "yes" && !out.includes(FOLD)) out.push(FOLD);
  return out;
}
function foldPick(settings) {
  const options2 = [
    { value: "no", label: "Keep them" },
    { value: "yes", label: "Fold to lower case" }
  ];
  if (settings.one("fold") === "yes") options2.reverse();
  return { kind: "choice", key: "fold", label: "Capital letters", options: options2 };
}
function textPick(settings) {
  return { kind: "lines", key: "text", label: "The text. \\u{AD} stands for the character U+00AD", values: settings.all("text"), whole: true };
}
function viewRequest(settings) {
  const normalizers = normalizersOf(settings);
  return create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text: textOf2(settings),
    steps: [...normalizers, WORDS],
    typedResult: { view: normalizers.length, offsets: 0 /* UTF8 */ }
  });
}
function cut(bytes4, s2) {
  return new TextDecoder().decode(bytes4.subarray(s2.start, s2.end));
}
function viewDoc(event2) {
  const typed2 = typedOf(event2);
  const mapping = typed2.mapping?.payload;
  if (mapping?.case !== "inline") throw new Error("the answer has no mapping between its views");
  const views2 = mapping.value.views.map((v) => ({ view: v.view, parent: v.parent, instance: v.instance, len: v.textLen, edits: decode(v.edits) }));
  const last4 = typed2.view;
  const [source, text] = [finalOf(event2).sourceText, typed2.rawText];
  const [sourceBytes, textBytes] = [new TextEncoder().encode(source), new TextEncoder().encode(text)];
  const find2 = (view) => {
    const v = views2.find((x) => x.view === view);
    if (!v) throw new Error(`the answer's mapping has no view ${view}`);
    return v;
  };
  if (find2(0).len !== sourceBytes.length || find2(last4).len !== textBytes.length) throw new Error("the answer's mapping does not fit its texts");
  const made = typed2.views;
  const steps2 = [];
  for (let v = find2(last4); v.parent !== void 0; v = find2(v.parent)) {
    steps2.unshift({ view: v.view, instance: v.instance, annotator: made[v.view]?.annotator ?? "", edits: v.edits.length, bytes: v.len });
    if (steps2.length > views2.length) throw new Error("the views of the answer do not form a tree");
  }
  const words2 = annotationsOf(typed2, "turbo:tokens").map((a) => {
    const lower = spanOf(a);
    const upper = mapSpan(views2, last4, 0, lower);
    return { text: cut(textBytes, lower), lower, upper, sent: cut(sourceBytes, upper) };
  });
  return { source, text, views: views2, last: last4, steps: steps2, marks: marks(views2, 0, last4), words: words2 };
}

// demo/web/src/learn/runs/offsets.ts
var MODES = {
  utf16: { mode: 1 /* UTF16 */, unit: "utf16", label: "UTF-16 units" },
  utf8: { mode: 0 /* UTF8 */, unit: "utf8", label: "UTF-8 bytes" },
  "code-point": { mode: 2 /* CODE_POINT */, unit: "codePoint", label: "code points" }
};
function unitOf(settings) {
  const asked3 = settings.one("offsets") ?? "utf16";
  if (!(asked3 in MODES)) throw new Error(`offsets is ${asked3}, and it must be utf16, utf8 or code-point`);
  return asked3;
}
function unitOfMode(mode) {
  const found2 = Object.values(MODES).find((m) => m.mode === mode);
  if (!found2) throw new Error("the answer is counted in a unit this page does not know");
  return found2.unit;
}
function unitPick(settings) {
  const own4 = settings.one("offsets") ?? "utf16";
  const keys = Object.keys(MODES);
  const order = keys.includes(own4) ? [own4, ...keys.filter((k) => k !== own4)] : keys;
  return { kind: "choice", key: "offsets", label: "Count in", options: order.map((k) => ({ value: k, label: MODES[k].label })) };
}
var FRAME_MS = 3400;
var MOVE_MS = 1100;
var offsets = recipe({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // Finding words needs no model.
  off: () => "",
  picks: (settings) => [textPick(settings), unitPick(settings)],
  request: (settings) => create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text: textOf2(settings),
    steps: [WORDS],
    typedResult: { view: 0, offsets: MODES[unitOf(settings)].mode }
  }),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box6, answer3) {
    const typed2 = typedOf(answer3);
    const unit2 = unitOfMode(typed2.offsets);
    const spans = annotationsOf(typed2, "turbo:tokens").map(spanOf);
    const c = counts(typed2.rawText);
    const words2 = wordsOf2(c, unit2, spans);
    if (!words2) {
      box6.replaceChildren(
        el("p", { class: "turbo-note turbo-where", text: noteOf(c, unit2, spans.length) }),
        el("p", { class: "turbo-error", text: "The server's offsets do not fall between this text's characters as the page counts them, so only the server's numbers are shown." }),
        el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The server's spans" }, rawTable(spans, unit2))
      );
      return;
    }
    box6.replaceChildren(el("p", { class: "turbo-note turbo-where", text: noteOf(c, unit2, words2.length) }), figure2(c, words2, unit2));
  }
});
function noteOf(c, unit2, found2) {
  const total = (u) => c[u][c[u].length - 1];
  const short2 = (u) => `${total(u)} ${u === "utf8" ? "bytes" : UNIT_NAME[u].many}`;
  const others = UNITS2.filter((u) => u !== unit2).map(short2);
  return `The server answered in ${UNIT_NAME[unit2].long}: ${found2} word${found2 === 1 ? "" : "s"} in ${total(unit2)} ${UNIT_NAME[unit2].long} of text (${others.join(", ")}).`;
}
function rawTable(spans, unit2) {
  return el(
    "table",
    { class: "turbo-matrix turbo-offsets-table" },
    el("caption", { text: `${spans.length} words, as the server counted them in ${UNIT_NAME[unit2].long}.` }),
    el("tr", {}, el("th", { scope: "col", text: "word" }), el("th", { scope: "col", text: `${UNIT_NAME[unit2].long} (from the server)` })),
    spans.map((s2, i) => el("tr", {}, el("th", { scope: "row", text: String(i + 1) }), el("td", { class: "cell", text: `${s2.start}..${s2.end}` })))
  );
}
function figure2(c, words2, unit2) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = story(c, words2, unit2);
  const cells = ladderCells(c);
  const rows4 = [...UNITS2.map((u) => unitRow(cells, u, u === unit2)), bandRow("words", "words", 3, words2.map((w) => ({ from: w.from, to: w.to, label: w.text })))];
  const counters = UNITS2.map((u) => ({ key: u, name: UNIT_NAME[u].one, hue: rows4[UNITS2.indexOf(u)].hue, shape: rows4[UNITS2.indexOf(u)].shape, values: c[u], note: u === unit2 ? "the server counted in these" : void 0 }));
  const pic = ladder(cells, rows4, breaksOf(cells, words2.map((w) => [w.from, w.to])), counters, "The text, one character to a cell, counted three ways", (at2) => readsAt(c, words2, at2));
  const says2 = el("p", { class: "turbo-says turbo-offsets-says", role: "status" });
  const pointed = el("p", { class: "turbo-pointed" });
  const head2 = (u) => u === unit2 ? `${UNIT_NAME[u].long} (from the server)` : UNIT_NAME[u].long;
  const rowsOf2 = words2.map((w, k) => {
    const r = el(
      "tr",
      {},
      el("th", { scope: "row", text: written2(w.text) }),
      UNITS2.map((u) => el("td", { class: `cell${u === unit2 ? " asked" : ""}`, text: `${c[u][w.from]}..${c[u][w.to]}` }))
    );
    return r;
  });
  const on = (k) => {
    const w = words2[k];
    pic.show(w.from, k, reduced ? 0 : 300);
    light(k);
    pointed.textContent = readsAt(c, words2, w.from);
    keepInSight(pointed, true);
  };
  const light = (k) => rowsOf2.forEach((r, i) => r.classList.toggle("lit", i === k));
  const table2 = el(
    "table",
    { class: "turbo-matrix turbo-offsets-table" },
    el("caption", { text: `${words2.length} word${words2.length === 1 ? "" : "s"}. The server counted in ${UNIT_NAME[unit2].long}; the other two columns are the page's count of the same places.` }),
    el("tr", {}, el("th", { scope: "col", text: "word" }), UNITS2.map((u) => el("th", { scope: "col", class: u === unit2 ? "asked" : void 0, text: head2(u) }))),
    rowsOf2
  );
  let at = 0;
  pic.onMove((place4) => {
    pointed.textContent = readsAt(c, words2, place4);
    keepInSight(pointed, true);
    const w = words2.findIndex((x) => place4 >= x.from && place4 < x.to);
    light(w >= 0 ? w : null);
  });
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      const f = frames[at];
      says2.textContent = f.says;
      pic.show(f.cursor, f.focus, reduced ? 0 : MOVE_MS);
      light(f.focus);
      pointed.textContent = readsAt(c, words2, f.cursor);
      keepInSight(pointed, false);
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "Three counts of one text", reduced, autoplay: true }
  );
  pointed.textContent = readsAt(c, words2, frames[at].cursor);
  const tableBox = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Every word in the three units" }, table2);
  rowWalk(tableBox, rowsOf2, (k, by) => {
    if (k !== null) return on(k);
    if (by === "over") return keepInSight(pointed, false);
    const f = frames[at];
    pic.show(f.cursor, f.focus, reduced ? 0 : 300);
    light(f.focus);
    pointed.textContent = readsAt(c, words2, f.cursor);
    keepInSight(pointed, false);
  });
  return el("div", { class: "turbo-offsets" }, el("div", { class: "turbo-stage" }, says2, pic.root, ticker, pointed), tableBox);
}

// demo/web/src/learn/runs/tokens.ts
init_esm();
init_dom();
init_turbo_analysis_pb();
init_turbo_typed_annotations_pb();

// demo/web/src/viz/tokenstory.ts
var ROWS2 = ["sentences", "words", "pieces"];
var MARKS = /* @__PURE__ */ new Set([".", "!", "?", "\u2026", "\u3002", "\uFF01", "\uFF1F"]);
var CLOSERS = /* @__PURE__ */ new Set(['"', "'", "\u201D", "\u2019", ")", "]", "\xBB"]);
var enc3 = new TextEncoder();
var dec3 = new TextDecoder();
var space2 = (ch) => /\s/u.test(ch);
var plural2 = (k, one2, many) => `${k} ${k === 1 ? one2 : many}`;
var ISOLATE = { open: "\u2068", close: "\u2069" };
var own3 = (t) => `${ISOLATE.open}${t}${ISOLATE.close}`;
var q = (t) => `"${own3(t)}"`;
function plain3(said3) {
  return said3.replace(/[\u2068\u2069]/gu, "");
}
function joined(items) {
  if (items.length <= 1) return items[0] ?? "";
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}
function listed3(items, most, keep) {
  if (items.length <= most) return joined(items);
  return `${items.slice(0, keep).join(", ")} and ${items.length - keep} more`;
}
function cellsOf2(c, s2) {
  const b = c.utf8;
  let from2 = 0;
  while (from2 + 1 < b.length && b[from2 + 1] <= s2.start) from2++;
  let to2 = from2;
  while (to2 < b.length - 1 && b[to2] < s2.end) to2++;
  return [Math.min(from2, c.chars.length), Math.max(to2, from2)];
}
var overlap = (a, b) => a.start < b.end && b.start < a.end;
function lanesOf(spans) {
  const ends = [];
  return spans.map(([from2, to2]) => {
    let lane = ends.findIndex((e) => e <= from2);
    if (lane < 0) lane = ends.length;
    ends[lane] = to2;
    return lane;
  });
}
function factsOf2(doc2) {
  const c = counts(doc2.text);
  const bytes4 = enc3.encode(doc2.text);
  const wordsOfPiece = doc2.pieces.map((p) => doc2.words.flatMap((w, k) => overlap(p.span, w.span) ? [k] : []));
  const piecesOfWord = doc2.words.map((w) => doc2.pieces.flatMap((p, k) => overlap(p.span, w.span) ? [k] : []));
  const pieceCells = doc2.pieces.map((p) => cellsOf2(c, p.span));
  return {
    c,
    bytes: bytes4,
    textOf: (s2) => dec3.decode(bytes4.subarray(s2.start, s2.end)),
    sentenceCells: doc2.sentences.map((s2) => cellsOf2(c, s2)),
    wordCells: doc2.words.map((w) => cellsOf2(c, w.span)),
    pieceCells,
    wordsOfPiece,
    piecesOfWord,
    loose: wordsOfPiece.flatMap((ws, k) => ws.length ? [] : [k]),
    unread: piecesOfWord.flatMap((ps, k) => ps.length ? [] : [k]),
    single: doc2.words.flatMap((w, k) => doc2.pieces.filter((p) => p.span.start === w.span.start && p.span.end === w.span.end).length === 1 ? [k] : []),
    lanes: lanesOf(pieceCells)
  };
}
function marksOf2(doc2, f) {
  const chars2 = f.c.chars;
  const ends = f.sentenceCells.map((s2) => s2[1]);
  const out = [];
  chars2.forEach((ch, i) => {
    if (!MARKS.has(ch)) return;
    const closes = ends.some((e) => {
      if (e <= i) return false;
      for (let j = i + 1; j < e; j++) if (!CLOSERS.has(chars2[j])) return false;
      return true;
    });
    let from2 = i;
    while (from2 > 0 && !space2(chars2[from2 - 1]) && !MARKS.has(chars2[from2 - 1])) from2--;
    const run4 = chars2.slice(from2, i).join("");
    out.push({ cell: i, ends: closes, name: run4 && i - from2 <= 12 ? run4 : null });
  });
  return out;
}
function covered(f) {
  const on = new Array(f.c.chars.length).fill(false);
  for (const [a, b] of f.wordCells) for (let i = a; i < b; i++) on[i] = true;
  return on;
}
var isPunct = (ch) => /[\p{P}\p{S}]/u.test(ch);
function wordsSays(doc2, f) {
  const n2 = doc2.words.length;
  const total = f.c.chars.length;
  const on = covered(f);
  const k = on.filter(Boolean).length;
  const head2 = `Words: ${n2}.`;
  if (k === total) return `${head2} ${n2 === 1 ? "It covers" : "Together they cover"} every character of the text.`;
  const left = f.c.chars.filter((_, i) => !on[i]);
  const spaces = left.some(space2);
  const punctLeft = left.filter(isPunct).length;
  const punctIn = f.c.chars.filter((ch, i) => on[i] && isPunct(ch)).length;
  const others = left.some((ch) => !space2(ch) && !isPunct(ch));
  const share3 = punctIn === 0 ? "" : punctLeft > punctIn ? "most " : "some ";
  let tail = "";
  if (!others && spaces && punctLeft) tail = `: spaces and ${share3}punctuation are left out`;
  else if (!others && spaces) tail = ": the spaces are left out";
  else if (!others && punctLeft) tail = `: ${share3}punctuation is left out`;
  return `${head2} ${n2 === 1 ? "It covers" : "They cover"} ${k} of the ${total} characters${tail}.`;
}
function joinsOf(doc2, f) {
  const chars2 = f.c.chars;
  const parts = [];
  let focus = null;
  let i = 0;
  while (i < chars2.length) {
    if (space2(chars2[i])) {
      i++;
      continue;
    }
    let j = i;
    while (j < chars2.length && !space2(chars2[j])) j++;
    const inside = f.wordCells.flatMap(([a, b], k) => a >= i && b <= j ? [k] : []);
    if (inside.length >= 2) {
      const whole2 = chars2.slice(0, i).every(space2) && chars2.slice(j).every(space2);
      if (inside.length <= 4) parts.push(`${q(chars2.slice(i, j).join(""))} has no space in it and is ${inside.length} words.`);
      else if (whole2) parts.push(`The text puts no space between its words, and the server still finds ${inside.length}.`);
      else parts.push(`${q(chars2.slice(i, j).join(""))} has no space in it, and the server still finds ${inside.length} words in it.`);
      focus = inside[0];
      break;
    }
    i = j;
  }
  for (let k = 0; k < doc2.words.length; k++) {
    const [a, b] = f.wordCells[k];
    const odd = chars2.slice(a, b).find((ch) => !/[\p{L}\p{N}\p{M}]/u.test(ch));
    if (odd === void 0) continue;
    const what = odd === "," ? "a comma" : odd === "." ? "a full stop" : odd === "'" || odd === "\u2019" ? "an apostrophe" : `the character ${q(odd)}`;
    parts.push(`${q(chars2.slice(a, b).join(""))} has ${what} in it and is 1 word.`);
    focus ??= k;
    break;
  }
  return parts.length && focus !== null ? { says: parts.join(" "), focus } : null;
}
function overhang(doc2, f, w, p) {
  const ws = doc2.words[w].span;
  const ps = doc2.pieces[p].span;
  const others = f.wordsOfPiece[p];
  return {
    before: ps.start < ws.start ? others.includes(w - 1) ? "starts in the word before it" : "starts before it" : null,
    after: ps.end > ws.end ? others.includes(w + 1) ? "runs on into the word after it" : "runs on past it" : null
  };
}
var named4 = (doc2, f, p) => `${q(f.textOf(doc2.pieces[p].span))} ${doc2.pieces[p].id}`;
function listedWith(doc2, f, w) {
  return f.loose.filter((p) => doc2.pieces[p].word === w);
}
function wordReads2(doc2, k, pieces4, f = factsOf2(doc2)) {
  const w = doc2.words[k];
  const text = f.textOf(w.span);
  const sentence4 = w.sentence ?? doc2.sentences.findIndex((s2) => overlap(s2, w.span));
  const inSentence = sentence4 !== void 0 && sentence4 >= 0 ? `, in sentence ${sentence4 + 1}` : "";
  const where2 = `${q(text)} is word ${k + 1} of ${doc2.words.length}${inSentence}, at bytes ${w.span.start} to ${w.span.end}.`;
  if (!pieces4) return where2;
  const ps = f.piecesOfWord[k];
  const out = [where2];
  if (!ps.length) out.push("No subword covers it.");
  else {
    const spans = ps.map((p) => doc2.pieces[p].span);
    const exact = ps.length === 1 && spans[0].start === w.span.start && spans[0].end === w.span.end;
    let reach2 = w.span.start;
    for (const s2 of [...spans].sort((a, b) => a.start - b.start)) if (s2.start <= reach2) reach2 = Math.max(reach2, s2.end);
    const cover = reach2 >= w.span.end;
    const hangs = ps.map((p) => ({ p, ...overhang(doc2, f, k, p) })).filter((h) => h.before || h.after);
    const how = (h) => [h.before, h.after].filter(Boolean).join(" and ");
    if (exact) out.push(`It is 1 subword, ${named4(doc2, f, ps[0])}.`);
    else if (ps.length === 1 && cover) out.push(`The subword ${named4(doc2, f, ps[0])} covers it, and ${how(hangs[0])}.`);
    else {
      const list6 = joined(ps.map((p) => named4(doc2, f, p)));
      if (!cover) out.push(`${ps.length === 1 ? "A subword covers" : "Subwords cover"} only part of it: ${list6}.`);
      else if (hangs.length) out.push(`${ps.length} subwords cover it: ${list6}.`);
      else out.push(`It is ${ps.length} subwords: ${list6}.`);
      for (const h of hangs) out.push(`${q(f.textOf(doc2.pieces[h.p].span))} ${how(h)}.`);
    }
  }
  const extra = listedWith(doc2, f, k);
  if (extra.length) {
    const after2 = extra.every((p) => doc2.pieces[p].span.start >= w.span.end);
    const before = extra.every((p) => doc2.pieces[p].span.end <= w.span.start);
    const side = after2 ? "after it" : before ? "before it" : "by it";
    const texts2 = joined(extra.map((p) => q(f.textOf(doc2.pieces[p].span))));
    const ids2 = joined(extra.map((p) => String(doc2.pieces[p].id)));
    out.push(extra.length === 1 ? `The ${texts2} ${side} is subword ${ids2}, which the server lists with this word.` : `The ${texts2} ${side} are subwords ${ids2}, which the server lists with this word.`);
  }
  return out.join(" ");
}
function closeUp(doc2, k, f = factsOf2(doc2)) {
  const ps = f.piecesOfWord[k];
  const w = doc2.words[k].span;
  if (!ps.length) return [{ text: f.textOf(w), id: null, piece: null, listed: false, note: "no subword" }];
  const tiles = ps.map((p) => {
    const s2 = doc2.pieces[p].span;
    const note5 = [s2.start < w.start ? "starts before this word" : null, s2.end > w.end ? "runs on past this word" : null].filter(Boolean).join(", ");
    return { text: f.textOf(s2), id: doc2.pieces[p].id, piece: p, listed: false, note: note5 || null };
  });
  for (const p of listedWith(doc2, f, k)) tiles.push({ text: f.textOf(doc2.pieces[p].span), id: doc2.pieces[p].id, piece: p, listed: true, note: null });
  return tiles;
}
function mostPieces(f) {
  let best2 = null;
  f.piecesOfWord.forEach((ps, k) => {
    if (ps.length && (best2 === null || ps.length > f.piecesOfWord[best2].length)) best2 = k;
  });
  return best2;
}
function noteOf2(doc2) {
  const b = enc3.encode(doc2.text).length;
  return `The server answered: ${plural2(doc2.sentences.length, "sentence", "sentences")}, ${plural2(doc2.words.length, "word", "words")} and ${plural2(doc2.pieces.length, "subword", "subwords")} in ${plural2(b, "byte", "bytes")}. The subwords are those of ${doc2.model}.`;
}
function story2(doc2, f = factsOf2(doc2)) {
  const out = [];
  const nW = doc2.words.length;
  const nP = doc2.pieces.length;
  const total = f.c.chars.length;
  let rows4 = [];
  let rings = [];
  const push = (kind, says2, more = {}) => {
    const cutting = more.cutting ?? null;
    if (cutting) rows4 = [...rows4, cutting];
    out.push({ kind, says: says2, rows: rows4, cutting, focus: null, rings, faint: kind !== "stops", marked: [], ...more });
  };
  push("text", `This is the text you sent: ${plural2(total, "character", "characters")}. The server split it three ways.`);
  const marks2 = marksOf2(doc2, f);
  const ending = marks2.filter((m) => m.ends).length;
  const head2 = `Sentences: ${doc2.sentences.length}.`;
  let said3;
  if (!marks2.length) said3 = `${head2} The text has no full stop, question mark or exclamation mark.`;
  else if (marks2.length === 1) said3 = `${head2} The text has 1 punctuation mark that can end a sentence, and it ${ending ? "does" : "does not"}.`;
  else {
    const tail = ending === marks2.length ? "and each of them does" : ending === 0 ? "and none of them does" : ending === 1 ? "and 1 of them does" : `and ${ending} of them do`;
    said3 = `${head2} The text has ${marks2.length} punctuation marks that can end a sentence, ${tail}.`;
  }
  push("sentences", said3, { cutting: "sentences" });
  const idle = marks2.filter((m) => !m.ends);
  if (idle.length) {
    rings = idle.map((m) => m.cell);
    const names2 = idle.flatMap((m) => m.name ? [q(m.name)] : []);
    const some2 = names2.length < idle.length;
    let says2;
    if (marks2.length === 1) says2 = names2.length ? `The one after ${names2[0]} ends no sentence.` : "It ends no sentence.";
    else {
      const count4 = idle.length === 1 ? "1 of them ends no sentence" : `${idle.length} of them end no sentence`;
      const which = names2.length === 1 ? `the one after ${names2[0]}` : `the ones after ${listed3(names2, 4, 3)}`;
      says2 = names2.length ? `${count4}: ${some2 ? "among them " : ""}${which}.` : `${count4}.`;
    }
    push("stops", says2);
  }
  push("words", nW ? wordsSays(doc2, f) : "The server found no word in this text.", { cutting: "words" });
  const joins = nW ? joinsOf(doc2, f) : null;
  if (joins) push("joins", joins.says, { focus: joins.focus });
  push("pieces", `Subwords: ${nP}, from the tokenizer of ${doc2.model}. A model reads neither sentences nor words. It reads the subwords in its own vocabulary.`, { cutting: "pieces" });
  let spelled = null;
  if (nW && nP) {
    const most = mostPieces(f);
    const single = f.single.length;
    const ofAll = nW === 1 ? null : single === 0 ? null : single === 1 ? `1 of the ${nW} words is 1 subword.` : `${single} of the ${nW} words are 1 subword each.`;
    if (most !== null && f.piecesOfWord[most].length > 1) {
      spelled = most;
      const ps = f.piecesOfWord[most].map((p) => q(f.textOf(doc2.pieces[p].span)));
      const list6 = ps.length <= 6 ? joined(ps) : `${ps.slice(0, 5).join(", ")} and ${ps.length - 5} more`;
      const rest2 = ofAll ?? (nW === 1 ? "" : "No word is exactly 1 subword.");
      push("spelled", `${q(f.textOf(doc2.words[most].span))} is 1 word and ${ps.length} subwords: ${list6}.${rest2 ? ` ${rest2}` : ""}`, { focus: most });
    } else {
      spelled = most;
      const tail = nW === 1 ? single ? "the one word is 1 subword." : "the one word is not exactly 1 subword." : single === 0 ? `none of the ${nW} words is exactly 1 subword.` : single === nW ? `each of the ${nW} words is 1 subword.` : single === 1 ? `1 of the ${nW} words is 1 subword.` : `${single} of the ${nW} words are 1 subword each.`;
      push("spelled", `No word here is split into more than one subword: ${tail}`, { focus: most });
    }
  }
  if (nW && f.loose.length) {
    const p = f.loose[0];
    const piece = doc2.pieces[p];
    const text = q(f.textOf(piece.span));
    const w = piece.word;
    let which;
    if (w !== void 0 && w < nW) {
      const side = piece.span.start >= doc2.words[w].span.end ? "after" : "before";
      which = `the ${text} ${side} ${q(f.textOf(doc2.words[w].span))}`;
    } else which = piece.span.start === 0 ? `${text} at the start of the text` : `${text} at bytes ${piece.span.start} to ${piece.span.end}`;
    const says2 = f.loose.length === 1 ? `1 subword is in no word, ${which}.` : `${f.loose.length} subwords are in no word, the first of them ${which}.`;
    push("between", `${says2} The model reads punctuation too.`, { focus: w !== void 0 && w < nW ? w : null, marked: f.loose });
  }
  const long = f.wordsOfPiece.findIndex((ws) => ws.length >= 2);
  if (nW && long >= 0) {
    const ws = f.wordsOfPiece[long];
    const names2 = listed3(ws.map((k) => q(f.textOf(doc2.words[k].span))), 4, 3);
    push("long", `A subword can be longer than a word: ${q(f.textOf(doc2.pieces[long].span))} covers the ${ws.length} words ${names2}.`, { focus: ws[0], marked: [long] });
  }
  if (nW && f.unread.length) {
    const first = f.unread[0];
    const name = q(f.textOf(doc2.words[first].span));
    const says2 = f.unread.length === 1 ? `There is 1 word that no subword covers, ${name}. It never reaches the model.` : `There are ${f.unread.length} words that no subword covers, starting with ${name}. They never reach the model.`;
    push("unread", says2, { focus: first });
  }
  push("end", `One text, split three ways: ${plural2(doc2.sentences.length, "sentence", "sentences")}, ${plural2(nW, "word", "words")} and ${plural2(nP, "subword", "subwords")}. A model's token limit counts the subwords.`, { focus: spelled });
  return out;
}
function sentenceTable(doc2) {
  const rows4 = doc2.sentences.map((s2, i) => [String(i + 1), `${s2.start}..${s2.end}`, String(doc2.words.filter((w) => overlap(w.span, s2)).length), String(doc2.pieces.filter((p) => overlap(p.span, s2)).length)]);
  rows4.push(["all", String(enc3.encode(doc2.text).length), String(doc2.words.length), String(doc2.pieces.length)]);
  return rows4;
}
function wordTable(doc2, f = factsOf2(doc2)) {
  return doc2.words.map((w, k) => [String(k + 1), w.sentence === void 0 ? "-" : String(w.sentence + 1), `${w.span.start}..${w.span.end}`, own3(f.textOf(w.span)), subwordsOf(doc2, k, f).join(", ") || "none"]);
}
function subwordsOf(doc2, k, f = factsOf2(doc2)) {
  const into = f.piecesOfWord[k].filter((p) => doc2.pieces[p].word !== k).map((p) => `(${own3(f.textOf(doc2.pieces[p].span))} ${doc2.pieces[p].id})`);
  const listed5 = doc2.pieces.flatMap((p) => p.word === k ? [`${own3(f.textOf(p.span))} ${p.id}`] : []);
  return [...into, ...listed5];
}
function wrapReads(doc2, f, word, wrapped) {
  const ps = f.piecesOfWord[word].filter((p) => wrapped.has(p));
  return ps.map((p) => `The two parts of ${q(f.textOf(doc2.pieces[p].span))} at the end of one line and the start of the next are one subword.`).join(" ");
}
var PICTURE_MOST = 1200;
function pictureCells(f, most = PICTURE_MOST) {
  const total = f.c.chars.length;
  if (total <= most) return total;
  const ends = f.wordCells.map((w) => w[1]).filter((e) => e <= most && e >= most - 60);
  if (ends.length) return Math.max(...ends);
  let k = most;
  while (k > 1 && cellWidth(f.c.chars[k]) === 0 && f.c.chars[k] !== "\n") k--;
  return k;
}
function cellWidth(ch) {
  if (ch === "\n" || /\p{M}/u.test(ch)) return 0;
  const cp = ch.codePointAt(0);
  const wide = cp >= 4352 && cp <= 4447 || cp >= 11904 && cp <= 12350 || cp >= 12353 && cp <= 13311 || cp >= 13312 && cp <= 19903 || cp >= 19968 && cp <= 40959 || cp >= 40960 && cp <= 42191 || cp >= 44032 && cp <= 55203 || cp >= 63744 && cp <= 64255 || cp >= 65072 && cp <= 65103 || cp >= 65280 && cp <= 65376 || cp >= 65504 && cp <= 65510 || cp >= 127744 && cp <= 128591 || cp >= 129280 && cp <= 129535 || cp >= 131072 && cp <= 262141;
  return wide ? 2 : 1;
}
function columnsOf(chars2) {
  const out = [0];
  for (const ch of chars2) out.push(out[out.length - 1] + cellWidth(ch));
  return out;
}
function linesByCells(cols, breaks, perLine) {
  const n2 = cols.length - 1;
  const per = Math.max(2, Math.floor(perLine));
  const out = [];
  let from2 = 0;
  while (from2 < n2) {
    let to2 = -1;
    let full = from2 + 1;
    for (let i = from2 + 1; i <= n2 && cols[i] - cols[from2] <= per; i++) {
      full = i;
      if (breaks[i] === "must") {
        to2 = i;
        break;
      }
      if (i === n2 || breaks[i] === "may") to2 = i;
    }
    if (to2 < 0) to2 = full;
    out.push([from2, to2]);
    from2 = to2;
  }
  return out;
}

// demo/web/src/learn/tokenrows.ts
init_dom();
var ROWS_LOOK = {
  cell: 12,
  small: 11,
  /** Below this width the cells are small and the row names move to the legend. */
  narrow: 470,
  names: 66,
  between: 16,
  /** The pitch of the three rows, and of a second lane of pieces. */
  row: 15,
  lane: 12,
  /** Room between the text's descenders and the sentence row. */
  gap: 3,
  /** The type size for a cell, so a monospace face's advance is about one cell. */
  type: 1.62,
  cutMs: 900
};
var ROW_NAME = {
  sentences: { one: "sentence", many: "sentences", hue: 0 },
  words: { one: "word", many: "words", hue: 3 },
  pieces: { one: "subword", many: "subwords", hue: 1 }
};
var blank = (ch) => /\s/u.test(ch);
var pictures = 0;
var glide = (t) => t * t * (3 - 2 * t);
function tokenRows(doc2, f, label) {
  const id = `tk${++pictures}`;
  const cells = f.c.chars.map((ch) => ({ ch }));
  const total = f.c.chars.length;
  const breaks = breaksOf(cells, f.wordCells);
  const starts = new Set(f.wordCells.map((w) => w[0]));
  const inWord = new Array(total).fill(false);
  for (const [a, b] of f.wordCells) for (let i = a; i < b; i++) inWord[i] = true;
  const mark = (i) => /\p{P}/u.test(f.c.chars[i]) && !inWord[i];
  for (let i = 1; i < total; i++) {
    if (breaks[i] === "may" && mark(i)) breaks[i] = null;
    else if (breaks[i] === null && mark(i - 1) && /[\u3000-\u303f\uff01-\uff0f\uff1a-\uff20]/u.test(f.c.chars[i - 1]) && starts.has(i)) breaks[i] = "may";
  }
  const cols = columnsOf(f.c.chars);
  const drawnCells = pictureCells(f);
  const drawnCols = cols.slice(0, drawnCells + 1);
  const marksOf3 = { sentences: f.sentenceCells, words: f.wordCells, pieces: f.pieceCells };
  const unread = new Set(f.unread);
  const countEls = ROWS2.map((key4) => {
    const value = el("b", { class: "tk-value", text: "0" });
    const word = el("span", { class: "tk-word", text: ROW_NAME[key4].many });
    const item = el("span", { class: `tk-count hue-${ROW_NAME[key4].hue}` }, el("i", { class: `tk-key ${key4}` }), value, word);
    return { key: key4, item, value, word, shown: -1 };
  });
  const setCount = (k, v) => {
    const c = countEls[k];
    if (c.shown === v) return;
    c.shown = v;
    c.value.textContent = String(v);
    c.word.textContent = v === 1 ? ROW_NAME[c.key].one : ROW_NAME[c.key].many;
  };
  const counts2 = el("div", { class: "tk-counts", "aria-hidden": "true" }, countEls.map((c) => c.item));
  const legend2 = el(
    "p",
    { class: "turbo-legend tk-legend" },
    ROWS2.map((key4) => el("span", { class: "tk-row-key" }, el("i", { class: `tk-key ${key4} hue-${ROW_NAME[key4].hue}` }), ROW_NAME[key4].many)),
    unread.size ? el("span", { class: "tk-unread-key" }, el("i", { class: "tk-key unread" }), "a word no subword covers") : null
  );
  const box6 = el("div", { class: "turbo-scroll tk-box" });
  const capped = drawnCells < total ? el("p", { class: "turbo-note tk-capped", text: `The picture shows the first ${drawnCells.toLocaleString("en-US")} characters. The tables below have every sentence and word.` }) : null;
  const root = el("div", { class: "tk-wrap" }, counts2, legend2, box6, capped);
  let shown3 = [];
  let rings = [];
  let faint = false;
  let lit = null;
  let marked = [];
  let cutting = null;
  let cut2 = null;
  let tell = () => {
  };
  let relaid = () => {
  };
  let wrapped = /* @__PURE__ */ new Set();
  let drawn2 = 0;
  let figure5 = null;
  let cellAt = () => null;
  let rowEls = { sentences: [], words: [], pieces: [] };
  let nameEls = { sentences: [], words: [], pieces: [] };
  let markEls = { sentences: [], words: [], pieces: [] };
  let cuts = [];
  let ringLayer = null;
  let litLayer = null;
  let spotsOf = () => [];
  let cellW = ROWS_LOOK.cell;
  let glyphH = 0;
  let baseline = 0;
  let ringY = 0;
  const layout2 = () => {
    const width = Math.max(260, Math.floor(box6.clientWidth || 640));
    drawn2 = width;
    const narrow = width < ROWS_LOOK.narrow;
    root.classList.toggle("narrow", narrow);
    const size2 = narrow ? ROWS_LOOK.small : ROWS_LOOK.cell;
    cellW = size2;
    const left = narrow ? 3 : ROWS_LOOK.names;
    const per = Math.max(6, Math.floor((width - left - 3) / size2));
    const ls = linesByCells(drawnCols, breaks, per);
    const fs = size2 * ROWS_LOOK.type;
    glyphH = Math.round(fs * 1.16) + ROWS_LOOK.gap;
    baseline = fs * 0.9;
    ringY = baseline - fs * 0.22;
    const lanes = ls.map((line2) => 1 + Math.max(0, ...f.pieceCells.flatMap((p, k) => onLine(p[0], p[1], line2) ? [f.lanes[k]] : [])));
    const heights = ls.map((_, li) => glyphH + 3 * ROWS_LOOK.row + (lanes[li] - 1) * ROWS_LOOK.lane);
    const tops = [];
    let y = 4;
    for (const h of heights) {
      tops.push(y);
      y += h + ROWS_LOOK.between;
    }
    const H3 = y - ROWS_LOOK.between + 4;
    const xOf = (cell, li) => left + (cols[cell] - cols[ls[li][0]]) * size2;
    const rowTop = (li, key4) => tops[li] + glyphH + ROWS2.indexOf(key4) * ROWS_LOOK.row;
    const lastOf = (line2) => {
      let b = line2[1];
      while (b > line2[0] && blank(f.c.chars[b - 1])) b--;
      return b;
    };
    spotsOf = (from2, to2) => ls.flatMap((line2, li) => {
      const part3 = onLine(from2, to2, line2);
      return part3 ? [{ x0: xOf(part3[0], li), x1: xOf(part3[1], li), top: tops[li] }] : [];
    });
    cellAt = (x, yy) => {
      const li = tops.findIndex((t, k) => yy >= t - ROWS_LOOK.between / 2 && yy < t + heights[k] + ROWS_LOOK.between / 2);
      if (li < 0) return null;
      const [a, b] = ls[li];
      const col = cols[a] + Math.floor((x - left) / size2);
      let cell = -1;
      for (let i = a; i < b; i++) if (cols[i + 1] > cols[i] && col >= cols[i] && col < cols[i + 1]) cell = i;
      if (cell < 0) return null;
      const dy = yy - tops[li] - glyphH;
      const row = dy < 0 ? "text" : dy < ROWS_LOOK.row ? "sentences" : dy < 2 * ROWS_LOOK.row ? "words" : "pieces";
      return { cell, row };
    };
    const fig = s("svg", { class: "tk-rows", viewBox: `0 0 ${width} ${H3}`, width, height: H3, tabindex: "0", role: "group", "aria-label": label });
    figure5 = fig;
    const defs = s("defs", {});
    const hatch = s("pattern", { id: `${id}-hatch`, width: 4, height: 4, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, s("line", { class: "tk-hatch", x1: 0, y1: 0, x2: 0, y2: 4 }));
    defs.append(hatch);
    fig.append(defs);
    litLayer = s("g", { class: "tk-lit" });
    fig.append(litLayer);
    rowEls = { sentences: [], words: [], pieces: [] };
    nameEls = { sentences: [], words: [], pieces: [] };
    markEls = { sentences: f.sentenceCells.map(() => []), words: f.wordCells.map(() => []), pieces: f.pieceCells.map(() => []) };
    cuts = [];
    wrapped = /* @__PURE__ */ new Set();
    ls.forEach((line2, li) => {
      const top = tops[li];
      const g = s("g", { class: "tk-line" });
      let before = null;
      for (let i = line2[0]; i < line2[1]; i++) {
        const ch = f.c.chars[i];
        const w = cols[i + 1] - cols[i];
        if (w === 0) {
          if (before && ch !== "\n") before.textContent += ch;
          continue;
        }
        before = null;
        if (blank(ch)) continue;
        if (/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u.test(ch)) {
          g.append(s("rect", { class: "tk-ch tk-hidden", x: n(xOf(i, li) + 2), y: n(top + 5), width: n(w * size2 - 4), height: n(glyphH - ROWS_LOOK.gap - 8), rx: 2 }));
          continue;
        }
        before = s("text", { class: w === 2 ? "tk-ch wide" : "tk-ch", x: n(xOf(i, li) + w * size2 / 2), y: n(top + baseline), "font-size": n(fs) }, ch);
        g.append(before);
      }
      const [a, b] = [line2[0], lastOf(line2)];
      const [x0, x1] = [xOf(a, li), xOf(b, li)];
      for (const key4 of ROWS2) {
        const y0 = rowTop(li, key4);
        const hue = ROW_NAME[key4].hue;
        if (!narrow) {
          const name = s("text", { class: "tk-name", x: 2, y: n(y0 + ROWS_LOOK.row / 2), "dominant-baseline": "central" }, ROW_NAME[key4].many);
          nameEls[key4].push(name);
          g.append(name);
        }
        const rg = s("g", { class: `tk-row tk-${key4} hue-${hue}` });
        const keepId = `${id}-k-${key4}-${li}`;
        const restId = `${id}-r-${key4}-${li}`;
        const keep = s("rect", { x: 0, y: n(y0 - 2), width, height: 60 });
        const rest2 = s("rect", { x: width, y: n(y0 - 2), width: 0, height: 60 });
        defs.append(s("clipPath", { id: keepId, clipPathUnits: "userSpaceOnUse" }, keep), s("clipPath", { id: restId, clipPathUnits: "userSpaceOnUse" }, rest2));
        const marks2 = s("g", { class: "tk-marks", "clip-path": `url(#${keepId})` });
        marksOf3[key4].forEach(([from2, to2], k) => {
          const part3 = onLine(from2, to2, line2);
          if (!part3) return;
          const [p0, p1] = [xOf(part3[0], li), xOf(part3[1], li)];
          let m;
          if (key4 === "sentences") {
            const ends = part3[1] === to2;
            m = sentenceMark(p0, ends ? p1 : Math.min(p1, x1), y0, part3[0] === from2, ends, k + 1);
          } else if (key4 === "words") {
            m = unread.has(k) ? s("rect", { class: "tk-band tk-none", x: n(p0 + 1.25), y: n(y0 + 3.5), width: n(Math.max(2, p1 - p0 - 2.5)), height: 8, rx: 4, style: `fill: url(#${id}-hatch)` }) : s("rect", { class: "tk-band", x: n(p0 + 1.25), y: n(y0 + 3.5), width: n(Math.max(2, p1 - p0 - 2.5)), height: 8, rx: 4 });
          } else {
            const ly = y0 + 3.5 + f.lanes[k] * ROWS_LOOK.lane;
            const [opens2, closes] = [part3[0] > from2, part3[1] < to2];
            if (opens2 || closes) wrapped.add(k);
            const x = opens2 ? p0 : p0 + 0.6;
            const w = Math.max(1.5, p1 - x - (closes ? 0 : 0.6));
            m = s("rect", { class: opens2 || closes ? "tk-tile open" : "tk-tile", x: n(x), y: n(ly), width: n(w), height: 8, rx: opens2 || closes ? 0 : 1 });
            if (opens2 || closes) m.setAttribute("stroke-dasharray", (opens2 && closes ? [w, 8, w, 8] : closes ? [w, 8, w + 8, 0] : [2 * w + 8, 8]).map(n).join(" "));
          }
          marks2.append(m);
          markEls[key4][k].push(m);
        });
        const whole2 = key4 === "sentences" ? s("rect", { class: "tk-whole", x: n(x0 + 1), y: n(y0 + 6.25), width: n(Math.max(0, x1 - x0 - 2)), height: 2.5, rx: 1.25, "clip-path": `url(#${restId})` }) : s("rect", { class: "tk-whole", x: n(x0 + 1), y: n(y0 + 3.5), width: n(Math.max(0, x1 - x0 - 2)), height: 8, rx: key4 === "words" ? 4 : 1, "clip-path": `url(#${restId})` });
        const low = y0 + ROWS_LOOK.row - 1 + (key4 === "pieces" ? (lanes[li] - 1) * ROWS_LOOK.lane : 0);
        const blade = s("g", { class: "tk-blade" }, s("line", { x1: 0, x2: 0, y1: n(y0), y2: n(low) }), s("path", { d: `M-3.5 ${n(y0 - 3)}L3.5 ${n(y0 - 3)}L0 ${n(y0 + 1.5)}Z` }));
        rg.append(marks2, whole2, blade);
        g.append(rg);
        rowEls[key4].push(rg);
        cuts.push({ row: key4, from: a, to: b, x0, x1, keep, rest: rest2, whole: whole2, blade });
      }
      fig.append(g);
    });
    ringLayer = s("g", { class: "tk-rings" });
    fig.append(ringLayer);
    for (const k of [...wrapped]) if (f.pieceCells[k][0] < drawnCells && f.pieceCells[k][1] > drawnCells && !ls.some((l) => l[0] > f.pieceCells[k][0] && l[0] < f.pieceCells[k][1])) wrapped.delete(k);
    box6.replaceChildren(fig);
    wire(fig);
    paint();
    relaid();
  };
  const sentenceMark = (x0, x1, y0, starts2, ends, number) => {
    const g = s("g", { class: "tk-sentence" });
    const mid = y0 + ROWS_LOOK.row / 2;
    let a = x0 + (starts2 ? 1.5 : 0);
    const b = x1 - (ends ? 1.5 : 0);
    if (starts2) {
      g.append(s("line", { class: "tk-cap", x1: n(a), x2: n(a), y1: n(mid - 5.5), y2: n(mid) }));
      const digits = String(number);
      g.append(s("text", { class: "tk-num", x: n(a + 2.5), y: n(mid), "dominant-baseline": "central" }, digits));
      a += 5 + digits.length * 6.4;
    }
    if (b > a) g.append(s("line", { class: "tk-bar", x1: n(a), x2: n(b), y1: n(mid), y2: n(mid) }));
    if (ends) g.append(s("line", { class: "tk-cap", x1: n(b), x2: n(b), y1: n(mid - 5.5), y2: n(mid) }));
    return g;
  };
  const placeCuts = () => {
    const width = cols[drawnCells];
    for (const c of cuts) {
      const [from2, to2] = [cols[c.from], cols[c.to]];
      const at = cutting && cutting.row === c.row ? cutting.at : width + 1;
      const local2 = Math.min(to2, Math.max(from2, at));
      const x = c.x0 + (local2 - from2) * cellW;
      const done = at >= to2;
      const begun = at > from2;
      c.keep.setAttribute("width", n(done ? drawn2 : Math.max(0, x)));
      c.rest.setAttribute("x", n(x));
      c.rest.setAttribute("width", n(done ? 0 : Math.max(0, drawn2 - x)));
      const live = !!cutting && cutting.row === c.row && begun && !done;
      c.blade.setAttribute("transform", `translate(${n(x)} 0)`);
      c.blade.classList.toggle("on", live);
      c.whole.classList.toggle("on", !done);
    }
  };
  const paintRows = () => {
    for (const key4 of ROWS2) {
      const on = shown3.includes(key4);
      for (const g of rowEls[key4]) g.classList.toggle("on", on);
      for (const t of nameEls[key4]) t.classList.toggle("waiting", !on);
    }
    countEls.forEach((c, k) => {
      const on = shown3.includes(c.key);
      c.item.classList.toggle("on", on);
      if (!cutting || cutting.row !== c.key) setCount(k, on ? marksOf3[c.key].length : 0);
    });
    placeCuts();
  };
  const paintLit = () => {
    const word = lit;
    const pieces4 = new Set(word === null ? [] : f.piecesOfWord[word]);
    const sentences = /* @__PURE__ */ new Set();
    if (word !== null) {
      const [a, b] = f.wordCells[word];
      f.sentenceCells.forEach(([s0, s1], k) => s0 < b && a < s1 && sentences.add(k));
    }
    markEls.words.forEach((ms, k) => ms.forEach((m) => m.classList.toggle("lit", k === word)));
    markEls.pieces.forEach((ms, k) => ms.forEach((m) => {
      m.classList.toggle("lit", pieces4.has(k));
      m.classList.toggle("marked", marked.includes(k) && !pieces4.has(k));
    }));
    markEls.sentences.forEach((ms, k) => ms.forEach((m) => m.classList.toggle("lit", sentences.has(k))));
    if (!litLayer) return;
    litLayer.replaceChildren();
    if (word !== null) {
      const [a, b] = f.wordCells[word];
      for (const s2 of spotsOf(a, b)) litLayer.append(s("rect", { class: "tk-glow", x: n(s2.x0 + 0.5), y: n(s2.top + 1), width: n(Math.max(2, s2.x1 - s2.x0 - 1)), height: n(glyphH - ROWS_LOOK.gap - 1), rx: 3 }));
    }
  };
  const paintRings = () => {
    if (!ringLayer) return;
    ringLayer.replaceChildren();
    ringLayer.classList.toggle("faint", faint);
    for (const cell of rings) {
      for (const s2 of spotsOf(cell, cell + 1)) ringLayer.append(s("circle", { class: "tk-ring", cx: n((s2.x0 + s2.x1) / 2), cy: n(s2.top + ringY), r: n(Math.max(cellW * 0.64, (s2.x1 - s2.x0) * 0.44)) }));
    }
  };
  const paint = () => {
    paintRows();
    paintLit();
    paintRings();
  };
  const finishCut = () => {
    cut2?.stop();
    cut2 = null;
    cutting = null;
    paintRows();
  };
  const show4 = (frame, ms) => {
    finishCut();
    const before = shown3;
    shown3 = [...frame.rows];
    rings = [...frame.rings];
    faint = frame.faint;
    const row = frame.cutting;
    if (row && !before.includes(row) && ms > 0 && root.isConnected) {
      const k = ROWS2.indexOf(row);
      const ends = marksOf3[row].map((m) => m[1]);
      cutting = { row, at: 0 };
      setCount(k, 0);
      paintRows();
      cut2 = move(
        ms,
        (t) => {
          if (!cutting) return;
          cutting.at = glide(t) * cols[drawnCells];
          placeCuts();
          setCount(k, t >= 1 ? ends.length : ends.filter((e) => cols[e] <= (cutting?.at ?? 0)).length);
        },
        () => root.isConnected,
        () => finishCut()
      );
    } else paintRows();
    paintRings();
  };
  const wordAt = (x, y) => {
    const at = cellAt(x, y);
    if (!at) return null;
    const k = f.wordCells.findIndex(([a, b]) => at.cell >= a && at.cell < b);
    if (k >= 0) return k;
    if (at.row !== "pieces" && at.row !== "text") return null;
    const p = f.pieceCells.findIndex(([a, b]) => at.cell >= a && at.cell < b);
    const w = p >= 0 ? doc2.pieces[p].word : void 0;
    return w !== void 0 && w < doc2.words.length ? w : null;
  };
  const local = (fig, e) => {
    const r = fig.getBoundingClientRect();
    const scale2 = r.width > 0 ? drawn2 / r.width : 1;
    return [(e.clientX - r.left) * scale2, (e.clientY - r.top) * scale2];
  };
  const wire = (fig) => {
    let hovered = null;
    const hover = (w) => {
      if (w === hovered) return;
      hovered = w;
      tell(w, "hover");
    };
    pointIn(fig, (e) => hover(wordAt(...local(fig, e))), () => hover(null), null);
    fig.addEventListener("click", (e) => {
      const w = wordAt(...local(fig, e));
      if (w !== null) tell(w, "pick");
    });
    fig.addEventListener("keydown", (e) => {
      const count4 = doc2.words.length;
      if (e.key === "Escape") {
        e.preventDefault();
        tell(null, "drop");
        return;
      }
      if (!count4) return;
      const now = lit ?? -1;
      const keys = { ArrowRight: now + 1, ArrowLeft: now < 0 ? 0 : now - 1, Home: 0, End: count4 - 1 };
      if (!(e.key in keys)) return;
      e.preventDefault();
      tell(Math.min(count4 - 1, Math.max(0, keys[e.key])), "pick");
    });
  };
  new ResizeObserver(() => {
    if (Math.abs((box6.clientWidth || 640) - drawn2) > 1) {
      finishCut();
      layout2();
    }
  }).observe(box6);
  layout2();
  return {
    root,
    show: show4,
    light(word, m) {
      lit = word;
      marked = m;
      paintLit();
    },
    onPoint(t) {
      tell = t;
    },
    wrapped: () => wrapped,
    onLayout(t) {
      relaid = t;
    }
  };
}

// demo/web/src/learn/runs/tokens.ts
var SENTENCES = "turbo-sentdetect:rules";
var PIECES = "turbo:subwords";
function models4(served2) {
  return (served2?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}
function modelOf(settings, ctx) {
  return settings.one("model") ?? models4(ctx.served)[0] ?? "";
}
function modelPick(settings, ctx) {
  const served2 = models4(ctx.served);
  const own4 = settings.one("model");
  const order = own4 && served2.includes(own4) ? [own4, ...served2.filter((m) => m !== own4)] : served2;
  return { kind: "choice", key: "model", label: "Model", options: order.map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") })) };
}
var tokens = recipe({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off(settings, ctx) {
    const [want, served2] = [settings.one("model"), models4(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served2.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    return served2.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  },
  picks: (settings, ctx) => [{ kind: "lines", key: "text", label: "The text", values: settings.all("text"), whole: true }, modelPick(settings, ctx)],
  request: (settings, ctx) => create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text: textOf2(settings),
    steps: [SENTENCES, WORDS, PIECES],
    model: modelOf(settings, ctx),
    typedResult: { view: 0, offsets: 0 /* UTF8 */ }
  }),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box6, answer3, request) {
    const doc2 = tokenDoc(answer3, request.model);
    box6.replaceChildren(el("p", { class: "turbo-note turbo-where", text: noteOf2(doc2) }), figure3(doc2));
  }
});
var FRAME_MS2 = 3400;
var CUT_MS = 900;
function modelName(typed2, asked3) {
  const refs2 = typed2.layers.find((l) => l.id === PIECES)?.modelRefs ?? [];
  const found2 = typed2.models.find((m) => refs2.includes(m.modelRef) && m.bundle?.id) ?? typed2.models.find((m) => m.annotator === PIECES && m.bundle?.id);
  const id = found2?.bundle?.id ?? "";
  return id ? id.slice(id.lastIndexOf("/") + 1) : asked3;
}
function tokenDoc(answer3, asked3) {
  const typed2 = typedOf(answer3);
  const size2 = new TextEncoder().encode(typed2.rawText).length;
  const span2 = (a) => {
    const s2 = a.spans[0];
    if (!s2) throw new Error("the server sent a mark with no span");
    if (!(s2.start <= s2.end && s2.end <= size2)) throw new Error(`the server sent a span, ${s2.start} to ${s2.end}, that is not inside the ${size2} bytes of the text`);
    return { start: s2.start, end: s2.end };
  };
  return {
    text: typed2.rawText,
    model: modelName(typed2, asked3),
    sentences: annotationsOf(typed2, "turbo:sentences").map(span2),
    words: annotationsOf(typed2, "turbo:tokens").map((a) => ({ span: span2(a), sentence: a.value.case === "token" ? a.value.value.sentenceIndex : void 0 })),
    pieces: annotationsOf(typed2, "turbo:subwords").map((a) => ({ span: span2(a), id: a.value.case === "subword" ? a.value.value.vocabId : 0, word: a.value.case === "subword" ? a.value.value.tokenIndex : void 0 }))
  };
}
function said2(text) {
  const out = [];
  let rest2 = text;
  for (let at = rest2.indexOf(ISOLATE.open); at >= 0; at = rest2.indexOf(ISOLATE.open)) {
    const end = rest2.indexOf(ISOLATE.close, at);
    if (end < 0) break;
    if (at > 0) out.push(rest2.slice(0, at));
    out.push(el("bdi", { text: rest2.slice(at + 1, end) }));
    rest2 = rest2.slice(end + 1);
  }
  if (rest2) out.push(plain3(rest2));
  return out;
}
function listed4(subwords) {
  if (!subwords.length) return el("td", { class: "vt-nothing", text: "none" });
  return el("td", { class: "tk-list" }, subwords.flatMap((s2, i) => i < subwords.length - 1 ? [el("span", {}, ...said2(s2), ","), " "] : [el("span", {}, ...said2(s2))]));
}
function closeUpOf(doc2, f, word) {
  return el(
    "div",
    { class: "tk-tiles" },
    closeUp(doc2, word, f).map(
      (t) => el(
        "span",
        { class: `tk-tile-big${t.id === null ? " none" : ""}${t.listed ? " listed" : ""}` },
        el("span", { class: "tk-tile-text", text: t.text }),
        el("span", { class: "tk-tile-id", text: t.id === null ? t.note ?? "" : String(t.id) }),
        t.id !== null && t.note ? el("span", { class: "tk-tile-note", text: t.note }) : null,
        t.listed ? el("span", { class: "tk-tile-note", text: "in no word" }) : null
      )
    )
  );
}
function figure3(doc2) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const f = factsOf2(doc2);
  const frames = story2(doc2, f);
  const pic = tokenRows(doc2, f, "The text, one character to a cell, with its sentences, words and subwords in three rows under it. Point at a word to read it, or press the left and right arrow keys to walk the words, Home and End for the first and the last, and Escape to let go.");
  const says2 = el("p", { class: "turbo-says tk-says", role: "status" });
  const line2 = el("p", { class: "tk-reads", "aria-live": "polite" });
  const close = el("div", { class: "tk-close" });
  const reading4 = el("div", { class: "tk-reading" }, line2, close);
  const sentenceRows = sentenceTable(doc2);
  const sentences = el(
    "table",
    { class: "turbo-matrix vt-table tk-table" },
    el("thead", {}, el("tr", {}, ["sentence", "bytes", "words", "subwords"].map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, sentenceRows.map((r) => el("tr", { class: r[0] === "all" ? "tk-all" : void 0 }, el("th", { scope: "row", text: r[0] }), r.slice(1).map((v) => el("td", { class: "num", text: v })))))
  );
  const wordRows = /* @__PURE__ */ new Map();
  const words2 = el(
    "table",
    { class: "turbo-matrix vt-table tk-table" },
    el("thead", {}, el("tr", {}, ["word", "sentence", "bytes", "text", "subwords"].map((h) => el("th", { scope: "col", text: h })))),
    el(
      "tbody",
      {},
      wordTable(doc2, f).map((r, k) => {
        const tr = el("tr", {}, el("th", { scope: "row", class: "num", text: r[0] }), el("td", { class: "num", text: r[1] }), el("td", { class: "num", text: r[2] }), el("td", { class: "tk-text" }, ...said2(r[3])), listed4(subwordsOf(doc2, k, f)));
        wordRows.set(k, tr);
        return tr;
      })
    )
  );
  const wordsBox = doc2.words.length ? el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Each word, with its subwords and their ids" }, words2) : null;
  const tables = el(
    "div",
    { class: "vt-tables" },
    el("p", { class: "vt-caption", text: "Each sentence, counted in words and in subwords." }),
    el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Each sentence, counted in words and in subwords" }, sentences),
    doc2.words.length ? el("p", { class: "vt-caption", text: "Each word, with its subwords and their ids." }) : null,
    wordsBox
  );
  if (wordsBox) rowWalk(wordsBox, [...wordRows.values()], (k, by) => point(k, by === "tap" ? "pick" : "hover"));
  let at = 0;
  let picked2 = null;
  let hovered = null;
  const render7 = () => {
    const frame = frames[at];
    const reader = hovered ?? picked2;
    const focus = reader ?? frame.focus;
    pic.light(focus, reader === null ? frame.marked : []);
    const pieces4 = frame.rows.includes("pieces");
    const wraps = focus !== null && pieces4 ? wrapReads(doc2, f, focus, pic.wrapped()) : "";
    line2.replaceChildren(...said2(focus === null ? doc2.words.length ? "Point at a word to see where it is, or click the picture and move through the words with the arrow keys." : "" : `${wordReads2(doc2, focus, pieces4, f)}${wraps ? ` ${wraps}` : ""}`));
    keepInSight(line2, reader !== null);
    close.replaceChildren(focus !== null && pieces4 ? closeUpOf(doc2, f, focus) : "");
    for (const [k, tr] of wordRows) tr.classList.toggle("lit", k === focus);
  };
  let first = true;
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      picked2 = null;
      says2.replaceChildren(...said2(frames[frame].says));
      pic.show(frames[frame], first || reduced ? 0 : CUT_MS);
      first = false;
      render7();
    },
    { ms: FRAME_MS2, times: readingTimes(frames.map((f2) => plain3(f2.says)), FRAME_MS2, CUT_MS), label: "One text split three ways", reduced, autoplay: true }
  );
  const play = ticker.querySelector(".turbo-play");
  play?.addEventListener("click", () => {
    if (play.textContent === "Pause") {
      picked2 = null;
      render7();
    }
  });
  function point(word, how) {
    if (how === "hover") hovered = word;
    else {
      picked2 = word;
      hovered = null;
      if (word !== null && play?.textContent === "Pause") play.click();
    }
    render7();
  }
  pic.onPoint(point);
  pic.onLayout(() => render7());
  return el(
    "div",
    { class: "tk-figure" },
    el("div", { class: "turbo-stage tk-stage" }, says2, pic.root, ticker, reading4),
    tables
  );
}

// demo/web/src/learn/runs/views.ts
init_dom();
init_turbo_analysis_pb();

// demo/web/src/viz/viewstory.ts
var enc4 = new TextEncoder();
var dec4 = new TextDecoder();
var slice = (bytes4, s2) => dec4.decode(bytes4.subarray(s2.start, s2.end));
var bytesOf2 = (text) => enc4.encode(text).length;
var plural3 = (n2, one2, many) => `${n2} ${n2 === 1 ? one2 : many}`;
function changesOf(doc2) {
  const [up, low] = [enc4.encode(doc2.source), enc4.encode(doc2.text)];
  const folds = new Set(doc2.steps.filter((s2) => s2.annotator === FOLD).map((s2) => s2.view));
  const out = [];
  doc2.marks.forEach((m, at) => {
    if (m.kind === "equal") return;
    const [sent2, view] = [slice(up, m.upper), slice(low, m.lower)];
    const step = Math.max(0, doc2.steps.findIndex((s2) => m.by.includes(s2.view)));
    out.push({ at, upper: m.upper, lower: m.lower, sent: sent2, view, kind: kindOf3(sent2, view, m.by.some((v) => folds.has(v))), step });
  });
  return out;
}
function kindsOf(changes) {
  const out = [];
  const steps2 = [...new Set(changes.map((c) => c.step))].sort((a, b) => a - b);
  for (const step of steps2) for (const c of changes) if (c.step === step && !out.includes(c.kind)) out.push(c.kind);
  return out;
}
var stepOf = (kind, changes) => Math.min(...changes.filter((c) => c.kind === kind).map((c) => c.step));
var ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];
var ordinal = (k) => ORDINALS[k] ?? `number ${k + 1}`;
function madeLater(doc2, step, total) {
  if (step <= 0) return "";
  const name = doc2.steps[step]?.annotator || doc2.steps[step]?.instance || "";
  const from2 = step === 1 ? "the normalized copy" : `the copy the ${ordinal(step - 1)} step made`;
  return ` The ${ordinal(step)} step${name ? `, ${name},` : ""} made ${total === 1 ? "it" : "them"} from ${from2}.`;
}
function bytesWords(s2) {
  return `bytes ${s2.start} to ${s2.end}`;
}
function pair(doc2) {
  const first = doc2.words.findIndex((w) => w.sent !== w.text);
  if (first < 0) return null;
  const f = doc2.words[first];
  const other = doc2.words.findIndex((w, k) => k !== first && w.text === f.text && w.sent !== f.sent);
  return { first, other };
}
function story3(doc2) {
  const changes = changesOf(doc2);
  const kinds2 = kindsOf(changes);
  const [sent2, view] = [bytesOf2(doc2.source), bytesOf2(doc2.text)];
  const lines2 = doc2.source.split("\n").length;
  const frames = [];
  const differs = doc2.words.findIndex((w) => w.sent !== w.text);
  const example = differs >= 0 ? { word: differs } : doc2.words.length ? { word: 0 } : null;
  const base2 = { labels: false, lower: false, turned: [], turning: null, words: false, focus: null, card: { focus: null, part: "both" }, says: "" };
  const add2 = (f) => {
    const last4 = frames[frames.length - 1] ?? base2;
    const next = { ...last4, turning: null, focus: null, ...f };
    if (!f.card) next.card = next.focus ? { focus: next.focus, part: "both" } : { focus: example, part: next.lower ? "both" : "sent" };
    frames.push(next);
  };
  add2({ says: `This is the text as it was sent: ${plural3(lines2, "line", "lines")}, ${plural3(sent2, "byte", "bytes")}.` });
  if (!changes.length) {
    add2({ lower: true, says: "The server's view of this text is the text itself: nothing in it needed normalizing." });
  } else {
    const seem = changes.length === 1 ? "1 place in it is not what it seems." : `${changes.length} places in it are not what they seem.`;
    const labelled3 = changes.some((c) => hidden2(c.sent));
    add2({ labels: true, says: labelled3 ? `${seem} A character that a reader cannot see is drawn as a small label.` : seem });
    const diff = view - sent2;
    const by = diff === 0 ? "the same length" : diff < 0 ? `${-diff} fewer` : `${diff} more`;
    add2({ lower: true, says: `The server did not read this text. It read a normalized copy, called a view, of ${plural3(view, "byte", "bytes")}: ${by}. Here is what changed, one kind at a time.` });
    const turned = [];
    for (const kind of kinds2) {
      turned.push(kind);
      const these = changes.filter((c) => c.kind === kind);
      add2({ turned: [...turned], turning: kind, card: { focus: { mark: these[0].at }, part: "both" }, says: kindSays(kind, these) + madeLater(doc2, stepOf(kind, changes), these.length) });
    }
  }
  if (!doc2.words.length) {
    add2({ words: true, says: "The server found no word in the view." });
    return frames;
  }
  add2({ words: true, says: `The server found ${plural3(doc2.words.length, "word", "words")} in the view.` });
  const p = pair(doc2);
  if (changes.length && p) {
    const f = doc2.words[p.first];
    add2({ focus: { word: p.first }, says: `"${f.text}" is ${bytesWords(f.lower)} of the view. Mapped back through the changes, it is ${bytesWords(f.upper)} of the text you sent, where it is written "${escaped(f.sent)}".` });
    if (p.other >= 0) {
      const o = doc2.words[p.other];
      const plainly = o.sent === o.text;
      const firstHidden = changes.filter((c) => c.lower.start >= f.lower.start && c.lower.end <= f.lower.end).every((c) => c.kind === "invisible");
      const written3 = plainly ? firstHidden ? "written without the hidden characters" : "written as it is in the view" : `written "${escaped(o.sent)}"`;
      add2({ focus: { word: p.other }, says: `"${o.text}" is also at ${bytesWords(o.lower)} of the view, which is ${bytesWords(o.upper)} of the text you sent, ${written3}. In the view the two are the same word.` });
    }
  } else if (changes.length) {
    const moved = doc2.words.findIndex((w) => w.upper.start !== w.lower.start || w.upper.end !== w.lower.end);
    if (moved < 0) add2({ says: "Every word is at the same bytes in both." });
    else {
      const w = doc2.words[moved];
      add2({ focus: { word: moved }, says: `Every word is written in the view as it was sent, and only its offsets change: "${w.text}" is ${bytesWords(w.lower)} of the view and ${bytesWords(w.upper)} of the text you sent.` });
    }
  }
  add2({ says: "Each word of the view is joined to its place in the text you sent." });
  return frames;
}
function faceOf(side, kind, frame) {
  if (side === "upper") return frame.labels ? "shown" : "plain";
  return frame.turned.includes(kind) ? "view" : "shown";
}
function walk(doc2) {
  const out = [];
  let last4 = null;
  for (const p of pieces3(doc2.marks, doc2.words.map((w) => w.lower))) {
    if (p.word !== null) {
      if (p.word !== last4) out.push({ word: p.word });
      last4 = p.word;
    } else {
      last4 = null;
      if (p.mark !== null) out.push({ mark: p.mark });
    }
  }
  return out;
}
function lowerTitle(frame, kinds2) {
  if (!frame.lower) return { title: "The view: not made yet", count: false };
  if (kinds2.every((k) => frame.turned.includes(k))) return { title: "The view the server read", count: true };
  return { title: "Normalizing the text", count: false };
}

// demo/web/src/learn/viewtext.ts
init_dom();
var STAGGER_MS = 900;
var STEP_MS = 140;
var enc5 = new TextEncoder();
var dec5 = new TextDecoder();
function labelledNodes(text, dots) {
  const out = [];
  let run4 = "";
  const flush = () => {
    if (run4) out.push(document.createTextNode(run4));
    run4 = "";
  };
  for (const ch of text) {
    if (ch === "\n" && !dots) {
      run4 += " ";
    } else if (labelled2(ch)) {
      flush();
      out.push(el("span", { class: "vt-label", title: `${nameOf2(ch) ?? "character"} ${codePoint(ch)}`, text: labelOf(ch) }));
    } else if (combining(ch)) {
      flush();
      out.push(el("span", { class: "vt-comb", title: `${nameOf2(ch) ?? "combining mark"} ${codePoint(ch)}`, text: `\u25CC${ch}` }));
    } else if (ch === " " && dots) {
      flush();
      out.push(el("span", { class: "vt-dot", text: " " }));
    } else run4 += ch;
  }
  flush();
  return out;
}
function setFace(m, face) {
  m.dataset.face = face;
  for (const f of m.children) {
    if (f.classList.contains(face)) f.removeAttribute("aria-hidden");
    else f.setAttribute("aria-hidden", "true");
  }
}
function viewText(doc2, changes) {
  const [up, low] = [enc5.encode(doc2.source), enc5.encode(doc2.text)];
  const byAt = new Map(changes.map((c) => [c.at, c]));
  const cut2 = pieces3(
    doc2.marks,
    doc2.words.map((w) => w.lower)
  );
  const marks2 = { upper: /* @__PURE__ */ new Map(), lower: /* @__PURE__ */ new Map() };
  const words2 = { upper: /* @__PURE__ */ new Map(), lower: /* @__PURE__ */ new Map() };
  const markList = { upper: [], lower: [] };
  const mark = (c, side) => {
    const faces = [el("span", { class: "vt-face plain" }, c.sent.replace(/\n/g, " ")), el("span", { class: "vt-face shown" }, labelledNodes(c.sent, true))];
    if (side === "lower") faces.push(el("span", { class: "vt-face view" }, labelledNodes(c.view, false)));
    const m = el("span", { class: `vt-mark vt-k-${c.kind}${c.view === "" ? " deleted" : ""}`, "data-mark": String(c.at) }, faces);
    setFace(m, side === "upper" ? "plain" : "shown");
    marks2[side].set(c.at, m);
    markList[side].push({ el: m, c, k: markList[side].length });
    return m;
  };
  const panelText = (side) => {
    const body2 = el("div", { class: "vt-text", tabindex: "0", role: "group" });
    let word = null;
    let wordAt = null;
    for (const p of cut2) {
      let node;
      if (p.mark !== null) {
        const c = byAt.get(p.mark);
        if (!c) throw new Error(`change ${p.mark} has no kind`);
        node = mark(c, side);
      } else {
        node = document.createTextNode(dec5.decode((side === "upper" ? up : low).subarray(side === "upper" ? p.upper.start : p.lower.start, side === "upper" ? p.upper.end : p.lower.end)));
      }
      if (p.word === null) {
        word = null;
        wordAt = null;
        body2.append(node);
        continue;
      }
      if (p.word !== wordAt || !word) {
        wordAt = p.word;
        word = el("span", { class: "vt-word", "data-word": String(p.word), style: `--wi: ${p.word}` });
        words2[side].set(p.word, word);
        body2.append(word);
      }
      word.append(node);
    }
    return body2;
  };
  const bytes4 = (text) => {
    const k = enc5.encode(text).length;
    return `${k} ${k === 1 ? "byte" : "bytes"}`;
  };
  const head2 = (title, text) => el("div", { class: "vt-head" }, el("span", { class: "vt-title", text: title }), el("span", { class: "vt-bytes", text: bytes4(text) }));
  const lowerName = el("span", { class: "vt-name" });
  const lowerBytes = el("span", { class: "vt-bytes", text: bytes4(doc2.text) });
  const lowerHead = el("div", { class: "vt-head" }, el("span", { class: "vt-title vt-titles" }, lowerName, el("span", { class: "vt-room", "aria-hidden": "true", text: "The view the server read" })), lowerBytes);
  const kinds2 = kindsOf(changes);
  const upperText = panelText("upper");
  const lowerText = panelText("lower");
  upperText.setAttribute("aria-label", "The text you sent. The left and right arrow keys move over its words.");
  lowerText.setAttribute("aria-label", "The view the server read. The left and right arrow keys move over its words.");
  const upper = el("section", { class: "vt-panel vt-upper" }, head2("The text you sent", doc2.source), upperText);
  const lower = el("section", { class: "vt-panel vt-lower" }, lowerHead, lowerText);
  const figures2 = ++count3;
  const ribbon = s("svg", { class: "vt-ribbon", "aria-hidden": "true" });
  const root = el("div", { class: "vt-pair still" }, upper, lower);
  root.append(ribbon);
  const measure = () => {
    if (!root.isConnected) return;
    const faces = [...root.querySelectorAll(".vt-face")];
    const wasStill = root.classList.contains("still");
    root.classList.add("vt-measure", "still");
    const widths = faces.map((f) => f.getBoundingClientRect().width);
    root.classList.remove("vt-measure");
    faces.forEach((f, k) => f.style.setProperty("--w", `${Math.ceil(widths[k] * 100) / 100}px`));
    upperText.style.minHeight = "";
    lowerText.style.minHeight = "";
    const faceNow = markList.upper.map((m) => m.el.dataset.face);
    const lowerNow = markList.lower.map((m) => m.el.dataset.face);
    for (const m of [...markList.upper, ...markList.lower]) m.el.dataset.face = "shown";
    for (const body2 of [upperText, lowerText]) {
      for (const w of body2.querySelectorAll(".vt-word")) w.classList.remove("vt-long");
      const room = body2.clientWidth;
      for (const w of body2.querySelectorAll(".vt-word")) if (room > 0 && w.getBoundingClientRect().width > room) w.classList.add("vt-long");
    }
    const most = parseFloat(getComputedStyle(upperText).maxHeight);
    const tallest = Math.min(upperText.scrollHeight, Number.isFinite(most) ? most : Infinity);
    markList.upper.forEach((m, k) => m.el.dataset.face = faceNow[k]);
    markList.lower.forEach((m, k) => m.el.dataset.face = lowerNow[k]);
    upperText.style.minHeight = `${Math.ceil(tallest)}px`;
    lowerText.style.minHeight = `${Math.ceil(tallest)}px`;
    void root.offsetWidth;
    if (!wasStill) root.classList.remove("still");
  };
  let frame = null;
  let lit = null;
  let tell = () => {
  };
  const elementOf = (side, f) => "word" in f ? words2[side].get(f.word) : marks2[side].get(f.mark);
  const box6 = (e) => {
    const rects = e.getClientRects();
    return rects.length ? rects[0] : e.getBoundingClientRect();
  };
  const gradId = `vt-grad-${figures2}`;
  const stops2 = ["end", "middle", "end"].map((c, k) => s("stop", { offset: String(k / 2), class: c }));
  const grad = s("linearGradient", { id: gradId, gradientUnits: "userSpaceOnUse", x1: 0, x2: 0, y1: 0, y2: 1 }, ...stops2);
  const band = s("path", { class: "band", fill: `url(#${gradId})` });
  const edge2 = s("path", { class: "edge" });
  const joined2 = s("g", { class: "joined" }, band, edge2);
  ribbon.append(s("defs", {}, grad), joined2);
  const drawRibbon = () => {
    const a = lit && frame?.lower && root.isConnected ? elementOf("upper", lit) : void 0;
    const b = a && lit ? elementOf("lower", lit) : void 0;
    const r = root.getBoundingClientRect();
    const ra = a ? box6(a) : null;
    const rb = b ? box6(b) : null;
    const inSight = (e, body2) => {
      if (!e) return false;
      const v = body2.getBoundingClientRect();
      return e.bottom > v.top && e.top < v.bottom;
    };
    if (!ra || !rb || !(rb.top - ra.bottom > 0) || !inSight(ra, upperText) || !inSight(rb, lowerText)) {
      joined2.classList.remove("on");
      return;
    }
    const [ax0, ax1, ay] = [ra.left - r.left, ra.right - r.left, ra.bottom - r.top];
    let [bx0, bx1] = [rb.left - r.left, rb.right - r.left];
    const by = rb.top - r.top;
    if (bx1 - bx0 < 3) [bx0, bx1] = [(bx0 + bx1) / 2 - 1.5, (bx0 + bx1) / 2 + 1.5];
    const mid = (ay + by) / 2;
    grad.setAttribute("y1", n(ay));
    grad.setAttribute("y2", n(by));
    band.setAttribute("d", `M${n(ax0)} ${n(ay)}L${n(ax1)} ${n(ay)}C${n(ax1)} ${n(mid)} ${n(bx1)} ${n(mid)} ${n(bx1)} ${n(by)}L${n(bx0)} ${n(by)}C${n(bx0)} ${n(mid)} ${n(ax0)} ${n(mid)} ${n(ax0)} ${n(ay)}Z`);
    edge2.setAttribute("d", `M${n(ax1)} ${n(ay)}C${n(ax1)} ${n(mid)} ${n(bx1)} ${n(mid)} ${n(bx1)} ${n(by)}M${n(bx0)} ${n(by)}C${n(bx0)} ${n(mid)} ${n(ax0)} ${n(mid)} ${n(ax0)} ${n(ay)}`);
    joined2.classList.add("on");
  };
  let follow2 = 0;
  let until = 0;
  const track = (ms) => {
    until = Math.max(until, performance.now() + ms);
    if (follow2) return;
    const tick = () => {
      drawRibbon();
      follow2 = performance.now() < until && root.isConnected ? requestAnimationFrame(tick) : 0;
    };
    follow2 = requestAnimationFrame(tick);
  };
  const setDelays = (list6, ms) => {
    const step = list6.length > 1 ? Math.min(STEP_MS, STAGGER_MS / (list6.length - 1)) : 0;
    list6.forEach((m, k) => m.el.style.setProperty("--delay", `${Math.round(ms > 0 ? k * step : 0)}ms`));
  };
  const show4 = (next, ms) => {
    const before = frame;
    frame = next;
    const still = !(ms > 0);
    root.classList.toggle("still", still);
    const labelling = !!next.labels && !before?.labels;
    setDelays(markList.upper, labelling && !still ? ms : 0);
    upper.classList.toggle("labels", next.labels);
    for (const m of markList.upper) setFace(m.el, faceOf("upper", m.c.kind, next));
    lower.classList.toggle("on", next.lower);
    lower.classList.toggle("words", next.words);
    const title = lowerTitle(next, kinds2);
    lowerName.textContent = title.title;
    lowerBytes.classList.toggle("vt-none", !title.count);
    lowerBytes.setAttribute("aria-hidden", title.count ? "false" : "true");
    lowerText.setAttribute("aria-hidden", next.lower ? "false" : "true");
    lowerText.tabIndex = next.lower ? 0 : -1;
    const turning = next.turning;
    const wasTurned = new Set(before?.turned ?? []);
    const turningMarks = markList.lower.filter((m) => m.c.kind === turning && !wasTurned.has(turning));
    for (const m of markList.lower) m.el.style.setProperty("--delay", "0ms");
    setDelays(turningMarks, still ? 0 : ms);
    const turned = new Set(next.turned);
    for (const m of markList.lower) {
      setFace(m.el, faceOf("lower", m.c.kind, next));
      m.el.classList.remove("glow");
    }
    if (!still && turningMarks.length) {
      void root.offsetWidth;
      for (const m of turningMarks) m.el.classList.add("glow");
    }
    if (still) {
      void root.offsetWidth;
      requestAnimationFrame(() => root.classList.remove("still"));
    }
    drawRibbon();
    track(still ? 0 : 2200);
  };
  const light = (f) => {
    lit = f;
    for (const side of ["upper", "lower"]) {
      for (const [k, w] of words2[side]) w.classList.toggle("lit", !!f && "word" in f && f.word === k);
      for (const [k, m] of marks2[side]) m.classList.toggle("lit", !!f && "mark" in f && f.mark === k);
    }
    drawRibbon();
  };
  const focusAt = (target) => {
    const t = target instanceof Element ? target : null;
    const w = t?.closest(".vt-word");
    if (w) return { word: Number(w.dataset.word) };
    const m = t?.closest(".vt-mark");
    if (m) return { mark: Number(m.dataset.mark) };
    return null;
  };
  const steps2 = walk(doc2);
  const same = (a, b) => a === null || b === null ? a === b : "word" in a ? "word" in b && a.word === b.word : "mark" in b && a.mark === b.mark;
  for (const [side, body2] of [
    ["upper", upperText],
    ["lower", lowerText]
  ]) {
    let hovered = null;
    const hover = (f) => {
      if (same(f, hovered)) return;
      hovered = f;
      tell(f, "hover");
    };
    pointIn(body2, (e) => side === "lower" && !frame?.lower || hover(focusAt(e.target)), () => hover(null), null);
    body2.addEventListener("scroll", () => drawRibbon(), { passive: true });
    body2.addEventListener("click", (e) => {
      if (side === "lower" && !frame?.lower) return;
      const f = focusAt(e.target);
      if (f) tell(f, "pick");
    });
    body2.addEventListener("keydown", (e) => {
      const total = steps2.length;
      if (e.key === "Escape") {
        e.preventDefault();
        tell(null, "pick");
        return;
      }
      if (!total) return;
      const now = steps2.findIndex((f) => same(f, lit));
      const keys = { ArrowRight: now + 1, ArrowLeft: now < 0 ? 0 : now - 1, Home: 0, End: total - 1 };
      if (!(e.key in keys)) return;
      e.preventDefault();
      const next = steps2[Math.min(total - 1, Math.max(0, keys[e.key]))];
      tell(next, "pick");
      elementOf(side, next)?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    });
  }
  let seenWidth = -1;
  new ResizeObserver(() => {
    const w = Math.round(root.clientWidth);
    if (w !== seenWidth) {
      seenWidth = w;
      measure();
    }
    drawRibbon();
  }).observe(root);
  void document.fonts?.ready.then(() => {
    measure();
    drawRibbon();
  });
  return {
    root,
    show: show4,
    light,
    onPoint(f) {
      tell = f;
    }
  };
}
var count3 = 0;

// demo/web/src/learn/wordcard.ts
init_dom();
var MOVE_MS2 = 600;
var bytesWord = (s2) => s2.start === s2.end ? `byte ${s2.start}` : `bytes ${s2.start} to ${s2.end}`;
var sentAs = sentName;
function cardReads(doc2, focus) {
  if (focus === null) return "Point at a word or a change to see it here, byte by byte.";
  const enc7 = new TextEncoder();
  const dec6 = new TextDecoder();
  const [src, view] = [enc7.encode(doc2.source), enc7.encode(doc2.text)];
  const cutOf = (bytes4, s2) => dec6.decode(bytes4.subarray(s2.start, s2.end));
  if ("word" in focus) {
    const w = doc2.words[focus.word];
    if (!w) return "";
    const changes = doc2.marks.filter((m2) => m2.kind !== "equal" && m2.upper.start < w.upper.end && m2.upper.end > w.upper.start);
    const said3 = `"${written2(w.text)}": ${bytesWord(w.upper)} in the text you sent, ${bytesWord(w.lower)} in the view.`;
    if (!changes.length) return `${said3} It is byte for byte the same in both.`;
    const each2 = changes.map((m2) => {
      const [a2, b2] = [cutOf(src, m2.upper), cutOf(view, m2.lower)];
      return b2 === "" ? `${sentAs(a2)} deleted` : `${sentAs(a2)} became ${viewName2(b2)}`;
    });
    return `${said3} ${changes.length === 1 ? "Its change" : `Its ${changes.length} changes`}: ${each2.join(", ")}.`;
  }
  const m = doc2.marks[focus.mark];
  if (!m) return "";
  const [a, b] = [cutOf(src, m.upper), cutOf(view, m.lower)];
  if (m.kind === "equal") return `An unchanged stretch: ${bytesWord(m.upper)} in the text you sent, ${bytesWord(m.lower)} in the view.`;
  if (b === "") return `${opens(sentAs(a))} at ${bytesWord(m.upper)} in the text you sent was deleted: nothing is left of it in the view, at byte ${m.lower.start}.`;
  if (a === "") return `"${written2(b)}" was added at ${bytesWord(m.lower)} in the view, at byte ${m.upper.start} of the text you sent.`;
  return `${opens(sentAs(a))} at ${bytesWord(m.upper)} in the text you sent became ${viewName2(b)} at ${bytesWord(m.lower)} in the view.`;
}
var opens = (name) => name.charAt(0).toUpperCase() + name.slice(1);
function spansOf(doc2, focus) {
  if ("word" in focus) {
    const w = doc2.words[focus.word];
    return w ? [w.upper, w.lower] : null;
  }
  const m = doc2.marks[focus.mark];
  return m ? [m.upper, m.lower] : null;
}
function rowParts(c) {
  const code = c.size + 12;
  const pips = code + (c.codeLines === 2 ? 10 : 0) + 6;
  return { code, pips, ruler: pips + 10 };
}
var PIP = 4;
function cellOf(c, cell, withParts, hue = "") {
  const s2 = c.size;
  const g = s("g", { class: `cell look-${cell.look}${cell.context ? " context" : ""}${hue ? ` vt-k-${hue}` : ""}` });
  g.append(s("rect", { class: "box", width: s2, height: s2, rx: Math.round(s2 * 0.16) }));
  const mid = s2 / 2;
  if (cell.look === "space") g.append(s("circle", { class: "space-dot", cx: mid, cy: mid, r: 1.8 }));
  else if (cell.look === "invisible") g.append(s("text", { class: "label", x: mid, y: mid + 3.5, "font-size": cell.label.length > 4 ? 8 : 9.5 }, cell.label));
  else g.append(s("text", { class: "glyph", x: mid, y: mid + s2 * 0.19, "font-size": n(s2 * 0.54) }, cell.label));
  if (!withParts || cell.context) return g;
  const parts = rowParts(c);
  const code = s("text", { class: "code", x: mid, y: parts.code });
  if (c.codeLines === 2) {
    code.append(s("tspan", { x: mid, dy: 0 }, "U+"), s("tspan", { x: mid, dy: 10 }, cell.code.slice(2)));
  } else code.textContent = cell.code;
  g.append(code);
  const count4 = cell.end - cell.start;
  const w = count4 * PIP + (count4 - 1) * 2;
  for (let k = 0; k < count4; k++) g.append(s("rect", { class: "pip", x: n(mid - w / 2 + k * (PIP + 2)), y: parts.pips, width: PIP, height: PIP, rx: 0.8 }));
  return g;
}
function rulerOf(c, row, y) {
  const g = s("g", { class: "ruler" });
  const [a, b] = [row.ticks[0], row.ticks[row.ticks.length - 1]];
  g.append(s("line", { class: "rule", x1: n(a), x2: n(b), y1: y, y2: y }));
  for (const x of row.ticks) g.append(s("line", { class: "tick", x1: n(x), x2: n(x), y1: y - 3, y2: y + 3 }));
  for (const num of row.numbers) g.append(s("text", { class: "num", x: n(num.x), y: y + 14 }, num.text));
  return g;
}
function wedgePath(w, y0, y1) {
  const m = (y0 + y1) / 2;
  const [[a, b], [c, d]] = [w.top, w.bottom];
  return `M${n(a)} ${n(y0)}L${n(b)} ${n(y0)}C${n(b)} ${n(m)} ${n(d)} ${n(m)} ${n(d)} ${n(y1)}L${n(c)} ${n(y1)}C${n(c)} ${n(m)} ${n(a)} ${n(m)} ${n(a)} ${n(y0)}Z`;
}
var clamp01 = (t) => Math.min(1, Math.max(0, t));
var part2 = (t, a, b) => ease(clamp01((t - a) / (b - a)));
function wordCard(host, options2 = {}) {
  const box6 = el("div", { class: "turbo-scroll turbo-card-box" });
  const reads = el("p", { class: "turbo-card-reads" });
  const root = el("div", { class: "turbo-card" }, box6, options2.reads === false ? null : reads);
  host.append(root);
  let moving = null;
  let shown3 = null;
  let drawnWidth = 0;
  const widthNow = () => Math.max(260, Math.floor(box6.clientWidth || host.clientWidth || 640));
  const draw2 = (doc2, focus, rows4, animate, kept3 = false) => {
    moving?.stop();
    const width = widthNow();
    drawnWidth = width;
    reads.textContent = doc2 && focus ? cardReads(doc2, focus) : "";
    const spans = doc2 && focus ? spansOf(doc2, focus) : null;
    const folds = new Set(doc2 ? doc2.steps.filter((st) => st.annotator === FOLD).map((st) => st.view) : []);
    const whole2 = doc2 && spans ? cardLayout(doc2.source, doc2.text, doc2.marks, spans[0], spans[1], width, folds) : cardLayout("", "", [], { start: 0, end: 0 }, { start: 0, end: 0 }, width);
    const c = rows4 === "sent" ? sentOnly(whole2) : whole2;
    const root2 = s("svg", { class: "turbo-card-svg", viewBox: `0 0 ${c.width} ${c.height}`, width: c.width, height: c.height, role: "img", "aria-label": reads.textContent || "The zoom card, empty" });
    box6.replaceChildren(root2);
    if (!spans) {
      root2.append(s("text", { class: "empty", x: n(width / 2), y: n(c.height / 2) }, "Point at a word or a change in the text above."));
      return;
    }
    const parts = rowParts(c);
    const rowNames = ["sent", "view"];
    const hues = c.rows.map((row) => row.cells.map(() => ""));
    for (const w of whole2.wedges) {
      for (let i = w.upper[0]; i < w.upper[1]; i++) hues[0][i] = w.hue;
      for (let i = w.lower[0]; i < w.lower[1]; i++) hues[1][i] = w.hue;
    }
    const only = rows4 === "sent";
    const rowGroups = c.rows.map((row, r) => {
      const g = s("g", { class: `row row-${r}` });
      const first = row.cells[0]?.x ?? 0;
      const waiting = only && r === 1;
      const name = c.names === "left" ? s("text", { class: `row-name${waiting ? " waiting" : ""}`, x: 4, y: n(c.top[r] + c.size / 2 + 4) }, rowNames[r]) : s("text", { class: `row-name${waiting ? " waiting" : ""}`, x: n(first), y: c.top[r] - 6 }, rowNames[r]);
      g.append(name);
      if (waiting) return g;
      row.cells.forEach((cell, i) => {
        const cg = cellOf(c, cell, true, hues[r][i]);
        cg.setAttribute("transform", `translate(${n(cell.x)} ${c.top[r]})`);
        g.append(cg);
      });
      g.append(rulerOf(c, row, c.top[r] + parts.ruler));
      return g;
    });
    const [y0, y1] = c.bridge;
    const links = s("g", { class: "links" });
    const joinLines = c.joins.map((j) => {
      const [a, b] = [c.rows[0].cells[j.from], c.rows[1].cells[j.to]];
      const line2 = s("line", { class: `join${j.context ? " context" : ""}`, x1: n(a.x + c.size / 2), y1: y0, x2: n(b.x + c.size / 2), y2: y1 });
      links.append(line2);
      return line2;
    });
    const wedgeShapes = c.wedges.map((w) => {
      const g = s("g", { class: `wedge k-${w.kind} vt-k-${w.hue}${w.context ? " context" : ""}` });
      g.append(s("path", { d: wedgePath(w, y0, y1) }));
      const y = (y0 + y1) / 2 + (w.lane === 0 ? -2 : 12);
      g.append(s("text", { class: "wedge-name", x: n(w.labelX), y: n(y) }, w.label));
      links.append(g);
      return g;
    });
    const ghosts = s("g", { class: "ghosts" });
    const falls = [];
    c.joins.forEach((j) => {
      const [a, b] = [c.rows[0].cells[j.from], c.rows[1].cells[j.to]];
      falls.push({ g: cellOf(c, a, false), from: [a.x, c.top[0]], to: [b.x, c.top[1]], scale: 1 });
    });
    c.wedges.forEach((w) => {
      const below = w.bottom[1] - w.bottom[0];
      for (let i = w.upper[0]; i < w.upper[1]; i++) {
        const a = c.rows[0].cells[i];
        const scale2 = below > 0 ? Math.min(1, below / (c.size * (w.upper[1] - w.upper[0]))) : 0.05;
        const toX = (w.bottom[0] + w.bottom[1]) / 2 - c.size * scale2 / 2 + (i - (w.upper[0] + w.upper[1] - 1) / 2) * c.size * scale2;
        falls.push({ g: cellOf(c, a, false), from: [a.x, c.top[0]], to: [toX, c.top[1] + c.size * (1 - scale2) / 2], scale: scale2 });
      }
    });
    for (const f of falls) {
      f.g.classList.add("ghost");
      ghosts.append(f.g);
    }
    if (only) {
      root2.append(rowGroups[1], rowGroups[0]);
      const reducedNow = matchMedia("(prefers-reduced-motion: reduce)").matches;
      moving = move(animate && !reducedNow ? MOVE_MS2 / 2 : 0, (t) => {
        const a = ease(clamp01(t));
        rowGroups[0].style.opacity = n(a);
        rowGroups[0].setAttribute("transform", `translate(0 ${n((1 - a) * -8)})`);
        if (t >= 1) rowGroups[0].removeAttribute("transform");
      }, () => root2.isConnected);
      return;
    }
    root2.append(links, rowGroups[1], rowGroups[0], ghosts);
    const lengths = joinLines.map((l) => Math.hypot(Number(l.getAttribute("x2")) - Number(l.getAttribute("x1")), y1 - y0));
    const step = (t) => {
      const arrive = kept3 ? 1 : part2(t, 0, 0.32);
      rowGroups[0].style.opacity = n(arrive);
      rowGroups[0].setAttribute("transform", `translate(0 ${n((1 - arrive) * -8)})`);
      const grow = part2(t, 0.18, 0.55);
      joinLines.forEach((l, i) => {
        l.style.strokeDasharray = `${n(lengths[i])}`;
        l.style.strokeDashoffset = n(lengths[i] * (1 - grow));
      });
      for (const g of wedgeShapes) {
        g.style.opacity = n(grow);
        g.setAttribute("transform", `translate(0 ${n(y0)}) scale(1 ${n(Math.max(1e-3, grow))}) translate(0 ${n(-y0)})`);
      }
      const fall = part2(t, 0.4, 0.92);
      for (const f of falls) {
        const x = f.from[0] + (f.to[0] - f.from[0]) * fall;
        const y = f.from[1] + (f.to[1] - f.from[1]) * fall;
        const k = 1 + (f.scale - 1) * fall;
        f.g.setAttribute("transform", `translate(${n(x)} ${n(y)}) scale(${n(k)})`);
        f.g.style.opacity = n(t >= 1 ? 0 : fall < 1e-3 ? 0 : 0.92 - 0.5 * part2(t, 0.86, 1));
      }
      rowGroups[1].style.opacity = n(part2(t, 0.7, 1));
      if (t >= 1) {
        ghosts.remove();
        joinLines.forEach((l) => {
          l.style.strokeDasharray = "";
          l.style.strokeDashoffset = "";
        });
        for (const g of wedgeShapes) g.removeAttribute("transform");
        rowGroups[0].removeAttribute("transform");
      }
    };
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    moving = move(animate && !reduced ? MOVE_MS2 : 0, step, () => root2.isConnected);
  };
  new ResizeObserver(() => {
    if (Math.abs(widthNow() - drawnWidth) > 1) draw2(shown3?.doc ?? null, shown3?.focus ?? null, shown3?.part ?? "both", false);
  }).observe(host);
  draw2(null, null, "both", false);
  return {
    show(doc2, focus, part3 = "both") {
      const sameFocusNow = !!shown3 && shown3.doc === doc2 && sameFocus(shown3.focus, focus);
      if (sameFocusNow && shown3.part === part3) return;
      const kept3 = sameFocusNow && shown3.part === "sent" && part3 === "both";
      shown3 = { doc: doc2, focus, part: part3 };
      draw2(doc2, focus, part3, focus !== null, kept3);
    }
  };
}
function sameFocus(a, b) {
  if (a === null || b === null) return a === b;
  if ("word" in a && "word" in b) return a.word === b.word;
  if ("mark" in a && "mark" in b) return a.mark === b.mark;
  return false;
}

// demo/web/src/learn/runs/views.ts
var figures = 0;
var FRAME_MS3 = 3400;
var MOVE_MS3 = 1100;
var IDLE = "Point at a word in either text to see where it is in the other.";
var ORDER3 = ["vt-says-box", "vt-pair", "turbo-clock", "vt-legend", "vt-reads-box", "vt-card"];
var WORD_ROWS = 60;
var CHANGE_ROWS = 60;
function andMore(total, rows4, one2, many) {
  return total > rows4 ? `and ${plural4(total - rows4, one2, many)}` : null;
}
var KIND_NAMES = {
  invisible: "an invisible character",
  space: "white space",
  composed: "a letter and its accent",
  compatible: "a compatibility character",
  case: "a capital letter",
  other: "any other change"
};
var enc6 = new TextEncoder();
var bytes3 = (text) => enc6.encode(text).length;
var plural4 = (k, one2, many) => `${k} ${k === 1 ? one2 : many}`;
function madeBy(doc2) {
  return doc2.steps.map((s2) => s2.annotator || s2.instance);
}
function noteSays(doc2, changes) {
  const by = madeBy(doc2);
  const made = by.length ? ` made by ${by.length === 1 ? by[0] : `${by.slice(0, -1).join(", ")} and ${by[by.length - 1]}`}` : "";
  return `The server answered: ${plural4(bytes3(doc2.source), "byte", "bytes")} sent, a view of ${plural4(bytes3(doc2.text), "byte", "bytes")}${made}, ${plural4(changes, "change", "changes")}, ${plural4(doc2.words.length, "word", "words")}.`;
}
function changesCaption(doc2, changes) {
  const by = madeBy(doc2);
  const made = by.length ? `, made by ${by.length === 1 ? by[0] : `${by.slice(0, -1).join(", ")} and ${by[by.length - 1]}`}` : "";
  return `${plural4(changes, "change", "changes")} between the text you sent (${plural4(bytes3(doc2.source), "byte", "bytes")}) and the view (${plural4(bytes3(doc2.text), "byte", "bytes")})${made}.`;
}
function wordsCaption(doc2) {
  const k = doc2.words.filter((w) => w.sent !== w.text).length;
  const head2 = `${plural4(doc2.words.length, "word", "words")}.`;
  if (!doc2.words.length) return "No word.";
  if (k === 0) return `${head2} None is written differently in the text you sent.`;
  return `${head2} ${k} ${k === 1 ? "is" : "are"} written differently in the text you sent.`;
}
function wordOrder(doc2) {
  const all = doc2.words.map((_, k) => k);
  return [...all.filter((k) => doc2.words[k].sent !== doc2.words[k].text), ...all.filter((k) => doc2.words[k].sent === doc2.words[k].text)];
}
var views = recipe({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // The words and the normalization steps need no model.
  off: () => "",
  picks: (settings) => [textPick(settings), foldPick(settings)],
  request: (settings) => viewRequest(settings),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box6, answer3) {
    const doc2 = viewDoc(answer3);
    const changes = changesOf(doc2);
    const note5 = el("p", { class: "turbo-note turbo-where", text: noteSays(doc2, changes.length) });
    box6.replaceChildren(note5, figure4(doc2, changes));
  }
});
function chips(text) {
  if (text === "") return el("span", { class: "vt-nothing", text: "nothing" });
  return el(
    "span",
    { class: "vt-chips" },
    [...text].map((ch) => el("span", { class: "vt-chip" }, el("span", { class: labelled2(ch) ? "g lab" : "g", text: glyphOf(ch) }), el("span", { class: "cp", text: codePoint(ch) })))
  );
}
var span = (s2) => `${s2.start}..${s2.end}`;
var moreRow = (says2, cols) => says2 ? el("tr", { class: "vt-more" }, el("td", { colspan: String(cols), text: says2 })) : null;
function figure4(doc2, changes) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = story3(doc2);
  const text = viewText(doc2, changes);
  const kinds2 = kindsOf(changes);
  const key4 = kinds2.length ? el(
    "p",
    { class: "turbo-legend vt-legend" },
    kinds2.map((k) => el("span", {}, el("i", { class: `vt-swatch vt-k-${k}` }), KIND_NAMES[k]))
  ) : null;
  const card2 = el("div", { class: "vt-card" });
  const says2 = el("p", { class: "turbo-says vt-says", role: "status" });
  const saysBox = el("div", { class: "vt-says-box" }, says2, el("div", { class: "vt-room", "aria-hidden": "true" }, frames.map((f) => el("p", { class: "turbo-says", text: f.says }))));
  const line2 = el("p", { class: "turbo-pointed vt-reads", "aria-live": "off" });
  const longest = [IDLE, ...doc2.words.map((_, word) => cardReads(doc2, { word })), ...changes.map((c) => cardReads(doc2, { mark: c.at }))].reduce((a, b) => b.length > a.length ? b : a);
  const lineBox = el("div", { class: "vt-reads-box" }, line2, el("p", { class: "turbo-pointed vt-room", "aria-hidden": "true", text: longest }));
  const id = `vt-${++figures}`;
  const changeRows = /* @__PURE__ */ new Map();
  const wordRows = /* @__PURE__ */ new Map();
  const changeTable = el(
    "table",
    { class: "turbo-matrix vt-table", "aria-labelledby": `${id}-changes` },
    el("thead", {}, el("tr", {}, ["#", "bytes sent", "sent", "bytes in the view", "in the view", "what happened"].map((h) => el("th", { scope: "col", text: h })))),
    el(
      "tbody",
      {},
      changes.slice(0, CHANGE_ROWS).map((c, k) => {
        const tr = el(
          "tr",
          { class: `vt-k-${c.kind}` },
          el("th", { scope: "row", class: "num", text: String(k + 1) }),
          el("td", { class: "num", text: span(c.upper) }),
          el("td", {}, chips(c.sent)),
          el("td", { class: "num", text: span(c.lower) }),
          el("td", {}, chips(c.view)),
          el("td", {}, el("i", { class: `vt-swatch vt-k-${c.kind}`, title: KIND_NAMES[c.kind] }), happened(c.kind, c.sent, c.view))
        );
        tr.dataset.hue = String(hueOf(c.kind));
        changeRows.set(c.at, tr);
        return tr;
      }),
      moreRow(andMore(changes.length, CHANGE_ROWS, "more change", "more changes"), 6)
    )
  );
  const order = wordOrder(doc2);
  const shownWords = order.slice(0, WORD_ROWS);
  const wordTable2 = el(
    "table",
    { class: "turbo-matrix vt-table", "aria-labelledby": `${id}-words` },
    el("thead", {}, el("tr", {}, ["word", "bytes in the view", "bytes sent", "sent as"].map((h) => el("th", { scope: "col", text: h })))),
    el(
      "tbody",
      {},
      shownWords.map((k) => {
        const w = doc2.words[k];
        const tr = el("tr", {}, el("th", { scope: "row", text: w.text }), el("td", { class: "num", text: span(w.lower) }), el("td", { class: "num", text: span(w.upper) }), el("td", {}, w.sent === w.text ? "" : el("code", { text: escaped(w.sent) })));
        wordRows.set(k, tr);
        return tr;
      }),
      moreRow(andMore(order.length, WORD_ROWS, "more word", "more words"), 4)
    )
  );
  const changesBox = changes.length ? el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The changes, one per row" }, changeTable) : null;
  const wordsBox = doc2.words.length ? el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The words, one per row" }, wordTable2) : null;
  const tables = el(
    "div",
    { class: "vt-tables" },
    // A caption sits above its table's scroll box, so it wraps to the page and not to the table.
    changes.length ? el("p", { class: "vt-caption", id: `${id}-changes`, text: changesCaption(doc2, changes.length) }) : null,
    changesBox,
    doc2.words.length ? el("p", { class: "vt-caption", id: `${id}-words`, text: wordsCaption(doc2) }) : null,
    wordsBox
  );
  const marks2 = [...changeRows.keys()];
  const how = (by) => by === "tap" ? "pick" : "hover";
  if (changesBox) rowWalk(changesBox, [...changeRows.values()], (i, by) => point(i === null ? null : { mark: marks2[i] }, how(by)));
  if (wordsBox) rowWalk(wordsBox, shownWords.map((k) => wordRows.get(k)), (i, by) => point(i === null ? null : { word: shownWords[i] }, how(by)));
  const zoom = wordCard(card2, { reads: false });
  let at = 0;
  let picked2 = null;
  let hovered = null;
  const render7 = () => {
    const own4 = frames[at].focus;
    const reader = hovered ?? picked2;
    const focus = reader ?? own4;
    text.light(focus);
    const shown3 = reader ? { focus: reader, part: "both" } : frames[at].card;
    zoom.show(doc2, shown3.focus, shown3.part);
    says2.textContent = frames[at].says;
    line2.textContent = reader ? cardReads(doc2, reader) : IDLE;
    keepInSight(line2, reader !== null);
    line2.setAttribute("aria-live", hovered === null && picked2 !== null ? "polite" : "off");
    for (const [k, tr] of changeRows) tr.classList.toggle("lit", !!focus && "mark" in focus && focus.mark === k);
    for (const [k, tr] of wordRows) tr.classList.toggle("lit", !!focus && "word" in focus && focus.word === k);
  };
  let first = true;
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      picked2 = null;
      text.show(frames[frame], first || reduced ? 0 : MOVE_MS3);
      first = false;
      render7();
    },
    { ms: FRAME_MS3, times: readingTimes(frames.map((f) => f.says), FRAME_MS3, MOVE_MS3), label: "Normalizing the text", reduced, autoplay: true }
  );
  const play = ticker.querySelector(".turbo-play");
  play?.addEventListener("click", () => {
    if (play.textContent === "Pause") {
      picked2 = null;
      render7();
    }
  });
  function point(f, how2) {
    if (how2 === "hover") hovered = f;
    else {
      picked2 = f;
      hovered = null;
      if (f && play?.textContent === "Pause") play.click();
    }
    render7();
  }
  text.onPoint(point);
  const parts = { "vt-says-box": saysBox, "vt-pair": text.root, "turbo-clock": ticker, "vt-legend": key4, "vt-reads-box": lineBox, "vt-card": card2 };
  return el("div", { class: "vt-figure" }, el("div", { class: "turbo-stage vt-stage" }, ORDER3.map((part3) => parts[part3])), tables);
}

// demo/web/src/learn/registry.ts
var RUNS = { embed: embed2, models: models3, offsets, tokens, views };
var FIGURES = {};

// demo/web/src/learn/boot.ts
function isLesson() {
  return document.body.classList.contains("manual");
}
async function ask2(call) {
  try {
    return { answer: await call(AbortSignal.timeout(15e3)) };
  } catch (failed2) {
    return { answer: null, failed: failed2 };
  }
}
function needs2() {
  return [...document.querySelectorAll("li.lesson-need")].map((item) => ({
    item,
    need: { kind: item.dataset.needKind ?? "", name: item.dataset.needName ?? "" }
  }));
}
function hardware(served2) {
  const lines2 = [...deviceLines(served2), ...absentLines(served2)];
  return el(
    "details",
    { class: "lesson-hardware" },
    el("summary", { text: `This server found ${served2.devices.length === 1 ? "1 device" : `${served2.devices.length} devices`}: ${deviceLines(served2).join("; ") || "none"}` }),
    el("ul", {}, lines2.map((line2) => el("li", { text: line2 })))
  );
}
var AGAIN_MS = 2e3;
var TRIES = 150;
function broken(block, why) {
  block.querySelector(":scope > .turbo-live")?.remove();
  const note5 = el("div", { class: "turbo-live" }, el("p", { class: "turbo-error", text: `This block could not be set up: ${why}` }));
  const fallback = block.querySelector(".turbo-fallback");
  if (fallback) fallback.after(note5);
  else block.prepend(note5);
  block.dataset.turboLive = "off";
}
async function start(asks = 0) {
  const blocks2 = [...document.querySelectorAll("figure.turbo-block")];
  const asked3 = needs2();
  if (!blocks2.length && !asked3.length) return;
  const [capabilities2, described, ready] = await Promise.all([
    ask2((signal) => analysis.capabilities({}, { signal })),
    ask2((signal) => demo.describe({}, { signal })),
    ask2((signal) => inference.serverReady({}, { signal }))
  ]);
  const served2 = capabilities2.answer;
  const forwarded = described.answer ? described.answer.forwardedWrites : null;
  const loading2 = Boolean(served2 && ready.answer && !ready.answer.ready);
  const patient = loading2 && asks < TRIES;
  const silent = !served2 ? down(capabilities2.failed) : loading2 ? loading(patient) : "";
  const unmet2 = silent ? [silent] : missing(asked3.map((a) => a.need), served2, forwarded);
  const reasons = [];
  for (const { need, item } of asked3) {
    const why = silent || missing([need], served2, forwarded)[0];
    item.classList.toggle("unmet", Boolean(why));
    item.querySelector(".need-why")?.remove();
    if (!why || silent) continue;
    item.append(el("span", { class: "need-why", text: " (missing)" }));
    reasons.push(el("li", {}, el("strong", { text: `${need.kind} ${need.name}: ` }), why));
  }
  const about = document.querySelector(".lesson-about") ?? document.querySelector("article.lesson h1");
  document.querySelector(".lesson-server")?.remove();
  about?.after(
    el(
      "div",
      { class: "lesson-server", role: "status" },
      silent ? el("p", { class: loading2 ? "lesson-down lesson-loading" : "lesson-down", text: silent }) : null,
      served2 ? hardware(served2) : null,
      reasons.length ? el("ul", { class: "lesson-missing" }, reasons) : null
    )
  );
  const context = { clients: rpc_exports, served: served2, forwarded, source: { kind: "live" } };
  const page2 = { context, unmet: unmet2 };
  const bring = async (block) => {
    const [kind, name] = [block.dataset.turboKind ?? "", block.dataset.turboName ?? ""];
    const recipe2 = kind === "run" ? RUNS[name] : void 0;
    const figure5 = kind === "figure" ? FIGURES[name] : void 0;
    if (recipe2) {
      if (!unmet2.length) await recipe2.ready?.(settingsOf(block.attributes), { ...context, signal: new AbortController().signal }).catch(() => void 0);
      mount(block, recipe2, page2);
    } else if (figure5 && !silent) {
      block.querySelector(":scope > .turbo-live")?.remove();
      const box6 = el("div", { class: "turbo-live" });
      block.prepend(box6);
      block.dataset.turboLive = "on";
      await figure5(box6, settingsOf(block.attributes), { ...context, signal: new AbortController().signal });
    }
  };
  await each(blocks2, bring, broken);
  if (patient) setTimeout(() => void start(asks + 1), AGAIN_MS);
}

// demo/web/src/main.ts
var stops = {
  analyze: stop,
  search: () => (stop4(), stop2()),
  vocabulary: stop5,
  models: stop3
};
function show3(name) {
  place2(name === "relationships");
  for (const [tab, stop6] of Object.entries(stops)) if (tab !== name) stop6();
  for (const b of document.querySelectorAll("nav.tabs button")) b.setAttribute("aria-selected", String(b.dataset.tab === name));
  for (const p of document.querySelectorAll("section.panel")) p.hidden = p.id !== `tab-${name}`;
}
function named5() {
  const want = location.hash.slice(1);
  return document.getElementById(`tab-${want}`) ? want : "embed";
}
function go(name) {
  if (location.hash !== `#${name}`) history.pushState(null, "", `#${name}`);
  show3(name);
}
async function start2() {
  const tabs = [...document.querySelectorAll("nav.tabs button")];
  tabs.forEach((b, i) => {
    b.addEventListener("click", () => go(b.dataset.tab ?? "embed"));
    b.addEventListener("keydown", (ev) => {
      const step = ev.key === "ArrowRight" ? 1 : ev.key === "ArrowLeft" ? -1 : 0;
      if (!step) return;
      ev.preventDefault();
      const next = tabs[(i + step + tabs.length) % tabs.length];
      next.focus();
      go(next.dataset.tab ?? "embed");
    });
  });
  await permits();
  init();
  init9();
  init15();
  init6();
  init14();
  init2();
  void init7();
  init4();
  init5();
  init12();
  init8();
  init17();
  init13();
  init3();
  init16();
  init11();
  addEventListener("hashchange", () => show3(named5()));
  addEventListener("popstate", () => show3(named5()));
  const first = named5();
  if (location.hash !== `#${first}`) history.replaceState(null, "", `#${first}`);
  show3(first);
}
void (isLesson() ? start() : start2());
