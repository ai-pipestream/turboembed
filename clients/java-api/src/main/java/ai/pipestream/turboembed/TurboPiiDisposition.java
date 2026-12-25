package ai.pipestream.turboembed;

import java.util.Objects;

/**
 * How the PII annotator disposed of one candidate span in {@code turbo:pii-candidates}.
 */
public sealed interface TurboPiiDisposition
        permits TurboPiiDisposition.Kept,
                TurboPiiDisposition.AllowedByRule,
                TurboPiiDisposition.NestedIn,
                TurboPiiDisposition.RejectedByRule,
                TurboPiiDisposition.Repeats {

    /** Returns the disposition's tag. */
    Kind kind();

    /** Native {@code TURBO_PII_DISPOSITION_*} tags. */
    enum Kind {
        KEPT(1),
        ALLOWED_BY_RULE(2),
        NESTED_IN(3),
        REJECTED_BY_RULE(4),
        REPEATS(5);

        private final int nativeCode;

        Kind(int nativeCode) {
            this.nativeCode = nativeCode;
        }

        public int nativeCode() {
            return nativeCode;
        }

        public static Kind fromNative(long nativeCode) {
            for (Kind kind : values()) {
                if (kind.nativeCode == nativeCode) {
                    return kind;
                }
            }
            throw new IllegalStateException("Unknown native PII disposition: " + nativeCode);
        }
    }

    /** Native {@code TURBO_PII_ALLOW_SCOPE_*} codes. */
    enum AllowScope {
        GLOBAL(1),
        KIND(2),
        /** A person's name inside a span an allow rule suppressed; its rule kind is {@code OWNER}. */
        ENCLOSING(3);

        private final int nativeCode;

        AllowScope(int nativeCode) {
            this.nativeCode = nativeCode;
        }

        public int nativeCode() {
            return nativeCode;
        }

        public static AllowScope fromNative(long nativeCode) {
            for (AllowScope scope : values()) {
                if (scope.nativeCode == nativeCode) {
                    return scope;
                }
            }
            throw new IllegalStateException("Unknown native PII allow scope: " + nativeCode);
        }
    }

    /** Native {@code TURBO_PII_ALLOW_RULE_*} codes. */
    enum AllowRuleKind {
        TERM(1),
        PATTERN(2),
        /** The rule index is the owner row of the same candidates layer (enclosing scope only). */
        OWNER(3);

        private final int nativeCode;

        AllowRuleKind(int nativeCode) {
            this.nativeCode = nativeCode;
        }

        public int nativeCode() {
            return nativeCode;
        }

        public static AllowRuleKind fromNative(long nativeCode) {
            for (AllowRuleKind ruleKind : values()) {
                if (ruleKind.nativeCode == nativeCode) {
                    return ruleKind;
                }
            }
            throw new IllegalStateException("Unknown native PII allow rule kind: " + nativeCode);
        }
    }

    /**
     * Native {@code TURBO_PII_REJECT_*} codes.
     *
     * <p>{@link #RULE_PRECEDENCE} covers four uses: the third and the
     * fourth are told apart from the others by their rule detector and missing
     * score, and from each other by their kind. The first two are both scored
     * model candidates, and the answer does not always separate them: the
     * first overlapped a rule mention when it was decided, but that mention
     * can itself end allow-suppressed, leaving no overlapping mention in the
     * result. First, a model's scored candidate that overlaps a mention a
     * rule found, other than as its repeat, or strictly inside it when
     * nested mentions are not kept. Second, a
     * model's scored city candidate on a name the city scanner's person
     * rules refuse as a bare city (a person word around it, and not one the
     * scanner reads as a city before a state or after a city label), though
     * no rule mention overlaps it.
     * Third, a bare city a rule found (an unscored rule row that no
     * following state or preceding city label anchors) that lies inside a
     * person span of the model: the city yields to that person candidate,
     * which can itself end
     * allow-suppressed. Fourth, a phone whose digits are those of a person's
     * number that a rule found, and a payment card, a passport number or a
     * street of the second pass where the first has its own reading of that
     * kind.
     */
    enum RejectReason {
        LABEL_REQUIRED(1),
        THRESHOLD(2),
        RULE_PRECEDENCE(3);

        private final int nativeCode;

        RejectReason(int nativeCode) {
            this.nativeCode = nativeCode;
        }

        public int nativeCode() {
            return nativeCode;
        }

        public static RejectReason fromNative(long nativeCode) {
            for (RejectReason reason : values()) {
                if (reason.nativeCode == nativeCode) {
                    return reason;
                }
            }
            throw new IllegalStateException("Unknown native PII reject reason: " + nativeCode);
        }
    }

    /** Kept as item {@code mentionIndex} of the {@code turbo:pii} layer. */
    record Kept(long mentionIndex) implements TurboPiiDisposition {
        public Kept {
            if (mentionIndex < 0 || mentionIndex > 0xFFFF_FFFFL) {
                throw new IllegalArgumentException("mentionIndex must be an unsigned 32-bit integer: " + mentionIndex);
            }
        }

        @Override
        public Kind kind() {
            return Kind.KEPT;
        }
    }

    /** Suppressed by an allow rule at {@code scope} and {@code ruleIndex}. */
    record AllowedByRule(AllowScope scope, AllowRuleKind ruleKind, long ruleIndex) implements TurboPiiDisposition {
        public AllowedByRule {
            Objects.requireNonNull(scope, "scope");
            Objects.requireNonNull(ruleKind, "ruleKind");
            if (ruleIndex < 0 || ruleIndex > 0xFFFF_FFFFL) {
                throw new IllegalArgumentException("ruleIndex must be an unsigned 32-bit integer: " + ruleIndex);
            }
        }

        @Override
        public Kind kind() {
            return Kind.ALLOWED_BY_RULE;
        }
    }

    /** Suppressed because it overlapped kept mention {@code mentionIndex}. */
    record NestedIn(long mentionIndex) implements TurboPiiDisposition {
        public NestedIn {
            if (mentionIndex < 0 || mentionIndex > 0xFFFF_FFFFL) {
                throw new IllegalArgumentException("mentionIndex must be an unsigned 32-bit integer: " + mentionIndex);
            }
        }

        @Override
        public Kind kind() {
            return Kind.NESTED_IN;
        }
    }

    /** Suppressed by a detector rule ({@code reason}). */
    record RejectedByRule(RejectReason reason) implements TurboPiiDisposition {
        public RejectedByRule {
            Objects.requireNonNull(reason, "reason");
        }

        @Override
        public Kind kind() {
            return Kind.REJECTED_BY_RULE;
        }
    }

    /** Coalesced into kept mention {@code mentionIndex}. */
    record Repeats(long mentionIndex) implements TurboPiiDisposition {
        public Repeats {
            if (mentionIndex < 0 || mentionIndex > 0xFFFF_FFFFL) {
                throw new IllegalArgumentException("mentionIndex must be an unsigned 32-bit integer: " + mentionIndex);
            }
        }

        @Override
        public Kind kind() {
            return Kind.REPEATS;
        }
    }

    /** Decodes one candidate disposition from its four unsigned 32-bit fields. */
    static TurboPiiDisposition fromNative(long disposition, long a, long b, long c) {
        return switch (Kind.fromNative(disposition)) {
            case KEPT -> new Kept(a);
            case ALLOWED_BY_RULE -> new AllowedByRule(
                    AllowScope.fromNative(a), AllowRuleKind.fromNative(b), c);
            case NESTED_IN -> new NestedIn(a);
            case REJECTED_BY_RULE -> new RejectedByRule(RejectReason.fromNative(a));
            case REPEATS -> new Repeats(a);
        };
    }
}
